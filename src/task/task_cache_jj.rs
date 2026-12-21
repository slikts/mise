use crate::task::task_cache::{CacheManifest, TaskCacheOutput};
use crate::task::task_source_checker::DirPruner;
use eyre::{Result, bail, eyre};
use ignore::overrides::Override;
use serde::Serialize;
use std::path::{Path, PathBuf};

/// Selects the storage backend for local task artifact caching.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum TaskCacheStoreKind {
    /// Stock local tar.zst + JSON directory store.
    #[default]
    Local,
    /// Tree-native Jujutsu store backed by `jj-lib`.
    Jj,
}

impl TaskCacheStoreKind {
    pub(crate) fn from_env() -> Result<Self> {
        let Some(value) = std::env::var_os("MISE_TASK_CACHE_STORE") else {
            return Ok(Self::default());
        };
        let value = value
            .into_string()
            .map_err(|_| eyre!("MISE_TASK_CACHE_STORE must be valid UTF-8"))?;
        Self::parse(Some(&value))
    }

    fn parse(value: Option<&str>) -> Result<Self> {
        match value.map(str::trim) {
            None | Some("") | Some("local") => Ok(Self::Local),
            Some("jj") => Ok(Self::Jj),
            Some(other) => {
                bail!("invalid MISE_TASK_CACHE_STORE value {other:?}; expected local or jj")
            }
        }
    }
}

/// Store-specific metadata surfaced in `--task-cache-explain` / `--task-cache-explain-json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct TaskCacheStoreExplanation {
    pub(crate) kind: &'static str,
    pub(crate) revision: Option<String>,
    pub(crate) source_commit: Option<String>,
    pub(crate) source_change: Option<String>,
}

/// Inputs needed to publish a task's declared outputs into the JJ cache store.
pub(crate) struct JjStoreRequest<'a> {
    pub(crate) key: &'a str,
    pub(crate) task_name: &'a str,
    pub(crate) task_identity: &'a str,
    pub(crate) task_root: &'a Path,
    pub(crate) roots: &'a [PathBuf],
    pub(crate) output: &'a [TaskCacheOutput],
    pub(crate) execution_duration: std::time::Duration,
    pub(crate) output_matcher: &'a Override,
    pub(crate) pruner: &'a DirPruner,
}

#[cfg(feature = "jj")]
mod imp {
    use super::*;
    use crate::dirs;
    use crate::file;
    use crate::hash;
    use crate::task::task_cache::CACHE_FORMAT_VERSION;
    use crate::task::task_source_checker::is_output;
    use eyre::WrapErr;
    use futures_util::StreamExt;
    use futures_util::io::{AllowStdIo, copy as async_copy};
    use jj_lib::backend::{ChangeId, CopyId, TreeValue};
    use jj_lib::commit::Commit;
    use jj_lib::config::{ConfigLayer, ConfigSource, StackedConfig};
    use jj_lib::default_backend_factories::{
        default_backend_factories, default_working_copy_factories,
    };
    use jj_lib::git_backend::GitBackend;
    use jj_lib::gitignore::GitIgnoreFile;
    use jj_lib::matchers::{
        DifferenceMatcher, EverythingMatcher, Matcher, NothingMatcher, PrefixMatcher,
    };
    use jj_lib::merged_tree_builder::MergedTreeBuilder;
    use jj_lib::object_id::ObjectId;
    use jj_lib::repo::{ReadonlyRepo, Repo};
    use jj_lib::repo_path::{RepoPath, RepoPathBuf};
    use jj_lib::settings::{SignBehavior, UserSettings};
    use jj_lib::working_copy::SnapshotOptions;
    use jj_lib::workspace::{
        DefaultWorkspaceLoaderFactory, WorkingCopyFreshness, Workspace, WorkspaceLoaderFactory,
    };
    use serde::Deserialize;
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs::{self, File};
    use std::path::Component;
    use std::sync::{Arc, Mutex};

    const ARTIFACT_VERSION: &str = "1";
    const PORTABLE_MODE_MASK: u32 = 0o777;
    const DEFAULT_FILE_MODE: u32 = 0o644;
    const DEFAULT_EXEC_MODE: u32 = 0o755;

    const TRAILER_VERSION: &str = "Mise-Artifact-Version";
    const TRAILER_CACHE_KEY: &str = "Mise-Cache-Key";
    const TRAILER_SOURCE_COMMIT: &str = "Mise-Source-Commit";
    const TRAILER_SOURCE_CHANGE: &str = "Mise-Source-Change";
    const TRAILER_MANIFEST: &str = "Mise-Manifest";

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(super) struct JjSourceIdentity {
        pub(super) commit_id: String,
        pub(super) change_id: String,
    }

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub(super) struct JjArtifactManifest {
        pub(super) format: u8,
        pub(super) key: String,
        #[serde(default)]
        pub(super) task_identity: String,
        pub(super) roots: Vec<String>,
        pub(super) output: Vec<TaskCacheOutput>,
        #[serde(default)]
        pub(super) restored_bytes: u64,
        #[serde(default)]
        pub(super) execution_duration_ns: u64,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        pub(super) workspace_prefix: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pub(super) empty_dirs: Vec<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        pub(super) modes: BTreeMap<String, u32>,
    }

    impl JjArtifactManifest {
        fn into_cache_manifest(self) -> Result<CacheManifest> {
            let mut roots = Vec::with_capacity(self.roots.len());
            for root in self.roots {
                let path = PathBuf::from(&root);
                ensure_safe_relative(&path)?;
                roots.push(path);
            }
            Ok(CacheManifest {
                format: self.format,
                key: self.key,
                task_identity: self.task_identity,
                artifact_checksum: None,
                roots,
                output: self.output,
                restored_bytes: self.restored_bytes,
                execution_duration_ns: self.execution_duration_ns,
            })
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(super) struct ParsedArtifact {
        pub(super) key: String,
        pub(super) source_commit: String,
        pub(super) source_change: String,
        pub(super) manifest: JjArtifactManifest,
    }

    enum CollectedEntry {
        File {
            abs: PathBuf,
            executable: bool,
            mode: u32,
            size: u64,
        },
        Symlink {
            target: String,
        },
        Directory,
    }

    pub(crate) struct JjTaskCacheStore {
        jj_root: PathBuf,
        workspace_prefix: PathBuf,
        captured_source: Mutex<Option<JjSourceIdentity>>,
    }

    impl JjTaskCacheStore {
        pub(crate) fn open(task_root: &Path) -> Result<Self> {
            let Some(jj_root) = find_jj_workspace_root(task_root) else {
                bail!(
                    "MISE_TASK_CACHE_STORE=jj requires a Jujutsu workspace (no .jj directory found for {})",
                    task_root.display()
                );
            };
            let canonical_task_root =
                dunce::canonicalize(task_root).unwrap_or_else(|_| task_root.to_path_buf());
            let workspace_prefix = canonical_task_root
                .strip_prefix(&jj_root)
                .map(Path::to_path_buf)
                .unwrap_or_default();
            Ok(Self {
                jj_root,
                workspace_prefix,
                captured_source: Mutex::new(None),
            })
        }

        pub(crate) async fn inspect(&self, key: &str) -> Result<TaskCacheStoreExplanation> {
            let jj_root = self.jj_root.clone();
            let key = key.to_string();
            run_jj(move || async move {
                let (_ws, repo) = load_workspace_and_repo(&jj_root).await?;
                if let Some((commit, parsed)) = find_artifact_commit(&repo, &key).await? {
                    Ok(TaskCacheStoreExplanation {
                        kind: "jj",
                        revision: Some(commit.id().hex()),
                        source_commit: Some(parsed.source_commit),
                        source_change: Some(parsed.source_change),
                    })
                } else {
                    Ok(TaskCacheStoreExplanation {
                        kind: "jj",
                        revision: None,
                        source_commit: None,
                        source_change: None,
                    })
                }
            })
            .await
        }

        pub(crate) async fn capture_source(&self, output_roots: &[PathBuf]) -> Result<()> {
            let jj_root = self.jj_root.clone();
            let workspace_prefix = self.workspace_prefix.clone();
            let output_roots = output_roots.to_vec();
            let identity = run_jj(move || async move {
                let _repo_lock = jj_repo_lock(&jj_root)?;
                capture_source_inner(&jj_root, &workspace_prefix, &output_roots).await
            })
            .await?;
            *self
                .captured_source
                .lock()
                .unwrap_or_else(|err| err.into_inner()) = Some(identity);
            Ok(())
        }

        pub(crate) async fn current_manifest(&self, key: &str) -> Result<Option<CacheManifest>> {
            let jj_root = self.jj_root.clone();
            let key = key.to_string();
            let expected_prefix = path_to_slash(&self.workspace_prefix)?;
            run_jj(move || async move {
                let (_ws, repo) = load_workspace_and_repo(&jj_root).await?;
                let Some((_commit, parsed)) = find_artifact_commit(&repo, &key).await? else {
                    return Ok(None);
                };
                if parsed.manifest.workspace_prefix != expected_prefix {
                    return Ok(None);
                }
                Ok(Some(parsed.manifest.into_cache_manifest()?))
            })
            .await
        }

        pub(crate) async fn materialize(
            &self,
            key: &str,
            staging_dir: &Path,
        ) -> Result<Option<CacheManifest>> {
            let jj_root = self.jj_root.clone();
            let key = key.to_string();
            let expected_prefix = path_to_slash(&self.workspace_prefix)?;
            let staging_dir = staging_dir.to_path_buf();
            run_jj(move || async move {
                let (_ws, repo) = load_workspace_and_repo(&jj_root).await?;
                let Some((commit, parsed)) = find_artifact_commit(&repo, &key).await? else {
                    return Ok(None);
                };
                if parsed.manifest.workspace_prefix != expected_prefix {
                    bail!(
                        "JJ task cache entry workspace prefix {:?} does not match {:?}",
                        parsed.manifest.workspace_prefix,
                        expected_prefix
                    );
                }
                materialize_commit_tree(&repo, &commit, &parsed.manifest, &staging_dir).await?;
                Ok(Some(parsed.manifest.into_cache_manifest()?))
            })
            .await
        }

        pub(crate) async fn store(&self, request: JjStoreRequest<'_>) -> Result<()> {
            let entries = collect_output_entries(
                request.task_root,
                request.roots,
                request.output_matcher,
                request.pruner,
            )?;
            let captured = self
                .captured_source
                .lock()
                .unwrap_or_else(|err| err.into_inner())
                .clone();
            let owned = OwnedStoreRequest {
                jj_root: self.jj_root.clone(),
                workspace_prefix: self.workspace_prefix.clone(),
                key: request.key.to_string(),
                task_name: request.task_name.to_string(),
                task_identity: request.task_identity.to_string(),
                roots: request.roots.to_vec(),
                output: request.output.to_vec(),
                execution_duration: request.execution_duration,
                entries,
            };
            run_jj(move || async move {
                let _repo_lock = jj_repo_lock(&owned.jj_root)?;
                let source = match captured {
                    Some(source) => source,
                    None => {
                        capture_source_inner(&owned.jj_root, &owned.workspace_prefix, &owned.roots)
                            .await?
                    }
                };
                store_entries_inner(owned, &source).await
            })
            .await
        }

        pub(crate) async fn remove(&self, key: &str) -> Result<()> {
            let jj_root = self.jj_root.clone();
            let key = key.to_string();
            run_jj(move || async move {
                let _repo_lock = jj_repo_lock(&jj_root)?;
                let (_ws, repo) = load_workspace_and_repo(&jj_root).await?;
                let change_id = artifact_change_id(&key, repo.store().change_id_length());
                let Some(resolved) = repo.resolve_change_id(&change_id).await? else {
                    return Ok(());
                };
                let mut to_abandon = Vec::new();
                for (_, commit_id) in resolved.visible_with_offsets() {
                    let commit = repo.store().get_commit_async(commit_id).await?;
                    if is_artifact_commit_for_key(&repo, &commit, &key) {
                        to_abandon.push(commit);
                    }
                }
                if to_abandon.is_empty() {
                    return Ok(());
                }
                let mut tx = repo.start_transaction();
                for commit in &to_abandon {
                    tx.repo_mut().record_abandoned_commit(commit);
                }
                tx.repo_mut().rebase_descendants().await?;
                tx.commit("mise: remove task artifact").await?;
                Ok(())
            })
            .await
        }
    }

    struct OwnedStoreRequest {
        jj_root: PathBuf,
        workspace_prefix: PathBuf,
        key: String,
        task_name: String,
        task_identity: String,
        roots: Vec<PathBuf>,
        output: Vec<TaskCacheOutput>,
        execution_duration: std::time::Duration,
        entries: BTreeMap<PathBuf, CollectedEntry>,
    }

    /// Runs a `!Send` `jj-lib` async closure on a dedicated OS thread with its own
    /// single-threaded Tokio runtime, avoiding both `!Send` bounds and nested-runtime panics.
    async fn run_jj<T, F, Fut>(op: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> Fut + Send + 'static,
        Fut: std::future::Future<Output = Result<T>>,
    {
        let (tx, rx) = tokio::sync::oneshot::channel();
        std::thread::Builder::new()
            .name("mise-jj-cache".into())
            .spawn(move || {
                let result = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(eyre::Report::from)
                    .and_then(|rt| rt.block_on(op()));
                let _ = tx.send(result);
            })
            .wrap_err("failed to spawn jj task cache worker thread")?;
        rx.await
            .map_err(|_| eyre!("jj task cache worker thread terminated unexpectedly"))?
    }

    pub(super) fn find_jj_workspace_root(dir: &Path) -> Option<PathBuf> {
        let start = dir.ancestors().find(|ancestor| ancestor.is_dir())?;
        let start = dunce::canonicalize(start).unwrap_or_else(|_| start.to_path_buf());
        for ancestor in start.ancestors() {
            if ancestor.join(".jj").is_dir() {
                return Some(ancestor.to_path_buf());
            }
            if ancestor.join(".git").exists() {
                return None;
            }
        }
        None
    }

    fn jj_repo_lock(jj_root: &Path) -> Result<fslock::LockFile> {
        let key = hash::hash_blake3_to_str(&jj_root.to_string_lossy());
        let lock_target = dirs::STATE
            .join("task-artifacts")
            .join(format!("jj-repo-{key}.lock"));
        crate::lock_file::LockFile::new(&lock_target)
            .with_callback(|path| debug!("waiting for jj task cache lock {}", path.display()))
            .lock()
    }

    fn build_user_settings(repo_path: &Path) -> Result<UserSettings> {
        let mut config = StackedConfig::with_defaults();
        let repo_config_path = repo_path.join("config.toml");
        if repo_config_path.is_file() {
            let _ = config.load_file(ConfigSource::Repo, repo_config_path);
        }
        let user_name = std::env::var("JJ_USER")
            .ok()
            .filter(|v| !v.is_empty())
            .or_else(|| {
                config
                    .get::<String>("user.name")
                    .ok()
                    .filter(|v| !v.is_empty())
            })
            .unwrap_or_else(|| "mise".to_string());
        let user_email = std::env::var("JJ_EMAIL")
            .ok()
            .filter(|v| !v.is_empty())
            .or_else(|| {
                config
                    .get::<String>("user.email")
                    .ok()
                    .filter(|v| !v.is_empty())
            })
            .unwrap_or_else(|| "mise@localhost".to_string());
        let op_hostname = std::env::var("HOSTNAME")
            .ok()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "localhost".to_string());
        let op_username = std::env::var("USER")
            .or_else(|_| std::env::var("USERNAME"))
            .ok()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "mise".to_string());

        let override_toml = format!(
            "[user]\nname = {}\nemail = {}\n[operation]\nhostname = {}\nusername = {}\n",
            serde_json::to_string(&user_name)?,
            serde_json::to_string(&user_email)?,
            serde_json::to_string(&op_hostname)?,
            serde_json::to_string(&op_username)?,
        );
        let layer = ConfigLayer::parse(ConfigSource::EnvBase, &override_toml)
            .wrap_err("failed to build JJ user settings layer")?;
        config.add_layer(layer);
        let home_dir = dirs::HOME.to_path_buf();
        UserSettings::from_config_and_home_dir(config, Some(home_dir))
            .wrap_err("failed to construct JJ user settings")
    }

    async fn load_workspace_and_repo(jj_root: &Path) -> Result<(Workspace, Arc<ReadonlyRepo>)> {
        let loader = DefaultWorkspaceLoaderFactory
            .create(jj_root)
            .wrap_err_with(|| format!("failed to open JJ workspace at {}", jj_root.display()))?;
        let settings = build_user_settings(loader.repo_path())?;
        let workspace = loader
            .load(
                &settings,
                &default_backend_factories(),
                &default_working_copy_factories(),
            )
            .wrap_err_with(|| format!("failed to load JJ workspace at {}", jj_root.display()))?;
        let repo = workspace
            .load_at_head()
            .await
            .wrap_err("failed to load JJ repository at head")?;
        Ok((workspace, repo))
    }

    fn load_base_ignores(repo: &ReadonlyRepo) -> Arc<GitIgnoreFile> {
        let mut ignores = GitIgnoreFile::empty();
        if let Some(git_backend) = repo.store().backend_impl::<GitBackend>() {
            let exclude_path = git_backend.git_repo_path().join("info").join("exclude");
            if exclude_path.is_file()
                && let Ok(chained) = ignores.chain_with_file(RepoPath::root(), exclude_path)
            {
                ignores = chained;
            }
        }
        ignores
    }

    async fn capture_source_inner(
        jj_root: &Path,
        workspace_prefix: &Path,
        output_roots: &[PathBuf],
    ) -> Result<JjSourceIdentity> {
        let (mut workspace, repo) = load_workspace_and_repo(jj_root).await?;
        let workspace_name = workspace.workspace_name().to_owned();
        let wc_commit_id = repo
            .view()
            .get_wc_commit_id(&workspace_name)
            .ok_or_else(|| {
                eyre!(
                    "JJ workspace '{}' has no working-copy commit",
                    workspace_name.as_symbol()
                )
            })?
            .clone();
        let wc_commit = repo.store().get_commit_async(&wc_commit_id).await?;

        let mut locked_ws = workspace.start_working_copy_mutation().await?;
        let freshness =
            WorkingCopyFreshness::check_stale(locked_ws.locked_wc(), &wc_commit, &repo).await?;
        match freshness {
            WorkingCopyFreshness::Fresh => {
                let base_ignores = load_base_ignores(&repo);
                let mut excluded_prefixes = Vec::new();
                for root in output_roots {
                    if let Ok(repo_path) = join_repo_path(workspace_prefix, root) {
                        excluded_prefixes.push(repo_path);
                    }
                }
                let start_tracking: Box<dyn Matcher> = if excluded_prefixes.is_empty() {
                    Box::new(EverythingMatcher)
                } else {
                    Box::new(DifferenceMatcher::new(
                        EverythingMatcher,
                        PrefixMatcher::new(excluded_prefixes),
                    ))
                };
                let snapshot_options = SnapshotOptions {
                    base_ignores,
                    progress: None,
                    start_tracking_matcher: start_tracking.as_ref(),
                    force_tracking_matcher: &NothingMatcher,
                    max_new_file_size: u64::MAX,
                };
                let (new_tree, _stats) = locked_ws.locked_wc().snapshot(&snapshot_options).await?;
                if new_tree.tree_ids_and_labels() != wc_commit.tree().tree_ids_and_labels() {
                    let mut tx = repo.start_transaction();
                    tx.set_is_snapshot(true);
                    tx.set_workspace_name(&workspace_name);
                    let new_wc_commit = tx
                        .repo_mut()
                        .rewrite_commit(&wc_commit)
                        .await
                        .set_tree(new_tree)
                        .write()
                        .await?;
                    tx.repo_mut().rebase_descendants().await?;
                    let updated_repo = tx.commit("snapshot working copy").await?;
                    locked_ws.finish(updated_repo.op_id().clone()).await?;
                    Ok(JjSourceIdentity {
                        commit_id: new_wc_commit.id().hex(),
                        change_id: new_wc_commit.change_id().reverse_hex(),
                    })
                } else {
                    Ok(JjSourceIdentity {
                        commit_id: wc_commit.id().hex(),
                        change_id: wc_commit.change_id().reverse_hex(),
                    })
                }
            }
            WorkingCopyFreshness::Updated(wc_op) => {
                drop(locked_ws);
                let reloaded = workspace.load_at(&wc_op).await?;
                let reloaded_id = reloaded
                    .view()
                    .get_wc_commit_id(&workspace_name)
                    .unwrap_or(&wc_commit_id);
                let reloaded_commit = reloaded.store().get_commit_async(reloaded_id).await?;
                Ok(JjSourceIdentity {
                    commit_id: reloaded_commit.id().hex(),
                    change_id: reloaded_commit.change_id().reverse_hex(),
                })
            }
            WorkingCopyFreshness::WorkingCopyStale | WorkingCopyFreshness::SiblingOperation => {
                Ok(JjSourceIdentity {
                    commit_id: wc_commit.id().hex(),
                    change_id: wc_commit.change_id().reverse_hex(),
                })
            }
        }
    }

    pub(super) fn artifact_change_id(key: &str, length: usize) -> ChangeId {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"mise-task-artifact-v1\0");
        hasher.update(key.as_bytes());
        let mut bytes = vec![0_u8; length];
        hasher.finalize_xof().fill(&mut bytes);
        ChangeId::new(bytes)
    }

    pub(super) fn format_artifact_description(
        task_name: &str,
        source: &JjSourceIdentity,
        manifest: &JjArtifactManifest,
    ) -> Result<String> {
        let clean_name: String = task_name
            .chars()
            .map(|ch| if ch == '\r' || ch == '\n' { ' ' } else { ch })
            .collect();
        let manifest_json = serde_json::to_string(manifest)?;
        Ok(format!(
            "private: mise task artifact {clean_name}\n\n\
             {TRAILER_VERSION}: {ARTIFACT_VERSION}\n\
             {TRAILER_CACHE_KEY}: {}\n\
             {TRAILER_SOURCE_COMMIT}: {}\n\
             {TRAILER_SOURCE_CHANGE}: {}\n\
             {TRAILER_MANIFEST}: {manifest_json}\n",
            manifest.key, source.commit_id, source.change_id
        ))
    }

    pub(super) fn parse_artifact_description(description: &str) -> Result<ParsedArtifact> {
        let mut version = None;
        let mut key = None;
        let mut source_commit = None;
        let mut source_change = None;
        let mut manifest_json = None;

        for line in description.lines() {
            if let Some((name, value)) = line.split_once(": ") {
                match name {
                    TRAILER_VERSION => version = Some(value),
                    TRAILER_CACHE_KEY => key = Some(value),
                    TRAILER_SOURCE_COMMIT => source_commit = Some(value),
                    TRAILER_SOURCE_CHANGE => source_change = Some(value),
                    TRAILER_MANIFEST => manifest_json = Some(value),
                    _ => {}
                }
            }
        }

        if version != Some(ARTIFACT_VERSION) {
            bail!("unsupported or missing JJ task artifact version");
        }
        let key = key
            .filter(|v| !v.is_empty())
            .ok_or_else(|| eyre!("missing JJ task artifact cache key"))?
            .to_string();
        let source_commit = source_commit
            .filter(|v| !v.is_empty())
            .ok_or_else(|| eyre!("missing JJ task artifact source commit"))?
            .to_string();
        let source_change = source_change
            .filter(|v| !v.is_empty())
            .ok_or_else(|| eyre!("missing JJ task artifact source change"))?
            .to_string();
        let manifest_json =
            manifest_json.ok_or_else(|| eyre!("missing JJ task artifact manifest"))?;
        let manifest: JjArtifactManifest = serde_json::from_str(manifest_json)
            .wrap_err("invalid JJ task artifact manifest JSON")?;
        if manifest.format != CACHE_FORMAT_VERSION {
            bail!("unsupported task cache manifest format {}", manifest.format);
        }
        if manifest.key != key {
            bail!("JJ task artifact manifest key does not match commit trailer");
        }
        Ok(ParsedArtifact {
            key,
            source_commit,
            source_change,
            manifest,
        })
    }

    fn is_artifact_commit_for_key(repo: &ReadonlyRepo, commit: &Commit, key: &str) -> bool {
        if commit.parent_ids() != [repo.store().root_commit_id().clone()] {
            return false;
        }
        parse_artifact_description(commit.description())
            .is_ok_and(|parsed| parsed.key == key && parsed.manifest.key == key)
    }

    async fn find_artifact_commit(
        repo: &Arc<ReadonlyRepo>,
        key: &str,
    ) -> Result<Option<(Commit, ParsedArtifact)>> {
        let change_id = artifact_change_id(key, repo.store().change_id_length());
        let Some(resolved) = repo.resolve_change_id(&change_id).await? else {
            return Ok(None);
        };
        let root_id = repo.store().root_commit_id();
        for (_, commit_id) in resolved.visible_with_offsets() {
            let commit = repo.store().get_commit_async(commit_id).await?;
            if commit.parent_ids() != [root_id.clone()] {
                continue;
            }
            if commit.tree().has_conflict() {
                continue;
            }
            if let Ok(parsed) = parse_artifact_description(commit.description())
                && parsed.key == key
                && parsed.manifest.key == key
            {
                return Ok(Some((commit, parsed)));
            }
        }
        Ok(None)
    }

    fn collect_output_entries(
        task_root: &Path,
        roots: &[PathBuf],
        output_matcher: &Override,
        pruner: &DirPruner,
    ) -> Result<BTreeMap<PathBuf, CollectedEntry>> {
        let mut entries = BTreeMap::<PathBuf, CollectedEntry>::new();
        for rel_root in roots {
            let abs_root = task_root.join(rel_root);
            let root_metadata = fs::symlink_metadata(&abs_root)?;
            if root_metadata.file_type().is_symlink() {
                if is_output(output_matcher, &abs_root, false) {
                    let target = read_symlink_utf8(&abs_root)?;
                    entries.insert(rel_root.clone(), CollectedEntry::Symlink { target });
                }
                continue;
            }
            for entry in pruner.walk_dir(&abs_root, false) {
                let entry = entry?;
                let abs = entry.path().to_path_buf();
                let rel = abs.strip_prefix(task_root)?.to_path_buf();
                ensure_safe_relative(&rel)?;
                let is_dir = entry.file_type().is_dir();
                if !is_output(output_matcher, &abs, is_dir) {
                    continue;
                }
                let metadata = fs::symlink_metadata(&abs)?;
                if metadata.file_type().is_symlink() {
                    let target = read_symlink_utf8(&abs)?;
                    entries.insert(rel, CollectedEntry::Symlink { target });
                } else if metadata.is_dir() {
                    entries.insert(rel, CollectedEntry::Directory);
                } else if metadata.is_file() {
                    let mode = metadata_mode(&metadata) & PORTABLE_MODE_MASK;
                    let executable = mode & 0o111 != 0;
                    entries.insert(
                        rel,
                        CollectedEntry::File {
                            abs,
                            executable,
                            mode,
                            size: metadata.len(),
                        },
                    );
                } else {
                    bail!("unsupported output file type: {}", rel.display());
                }
            }
        }
        Ok(entries)
    }

    async fn store_entries_inner(req: OwnedStoreRequest, source: &JjSourceIdentity) -> Result<()> {
        let OwnedStoreRequest {
            jj_root,
            workspace_prefix,
            key,
            task_name,
            task_identity,
            roots,
            output,
            execution_duration,
            entries,
        } = req;
        let (_ws, repo) = load_workspace_and_repo(&jj_root).await?;
        let store = repo.store();
        let mut tree_builder = MergedTreeBuilder::new(store.empty_merged_tree());
        let mut restored_bytes = output.iter().fold(0_u64, |total, line| {
            let bytes = match line {
                TaskCacheOutput::Stdout(line) | TaskCacheOutput::Stderr(line) => line.len() as u64,
            };
            total.saturating_add(bytes)
        });

        let mut leaf_paths = BTreeSet::<PathBuf>::new();
        let mut dirs = Vec::<PathBuf>::new();
        let mut modes = BTreeMap::<String, u32>::new();

        for (rel, entry) in entries {
            match entry {
                CollectedEntry::File {
                    abs,
                    executable,
                    mode,
                    size,
                } => {
                    let repo_path = join_repo_path(&workspace_prefix, &rel)?;
                    let file = File::open(&abs).wrap_err_with(|| {
                        format!("failed to open output file {}", abs.display())
                    })?;
                    let mut reader = AllowStdIo::new(file);
                    let file_id = store.write_file(&repo_path, &mut reader).await?;
                    tree_builder.set_or_remove(
                        repo_path,
                        Some(TreeValue::File {
                            id: file_id,
                            executable,
                            copy_id: CopyId::placeholder(),
                        }),
                    );
                    restored_bytes = restored_bytes.saturating_add(size);
                    let default_mode = if executable {
                        DEFAULT_EXEC_MODE
                    } else {
                        DEFAULT_FILE_MODE
                    };
                    if mode != default_mode {
                        modes.insert(path_to_slash(&rel)?, mode);
                    }
                    leaf_paths.insert(rel);
                }
                CollectedEntry::Symlink { target } => {
                    let repo_path = join_repo_path(&workspace_prefix, &rel)?;
                    let symlink_id = store.write_symlink(&repo_path, &target).await?;
                    tree_builder.set_or_remove(repo_path, Some(TreeValue::Symlink(symlink_id)));
                    leaf_paths.insert(rel);
                }
                CollectedEntry::Directory => {
                    dirs.push(rel);
                }
            }
        }

        let mut empty_dirs = Vec::new();
        for dir in dirs {
            if !leaf_paths.iter().any(|leaf| leaf.starts_with(&dir)) {
                empty_dirs.push(path_to_slash(&dir)?);
            }
        }

        let tree = tree_builder.write_tree().await?;
        let manifest = JjArtifactManifest {
            format: CACHE_FORMAT_VERSION,
            key: key.clone(),
            task_identity,
            roots: roots
                .iter()
                .map(|root| path_to_slash(root))
                .collect::<Result<Vec<_>>>()?,
            output,
            restored_bytes,
            execution_duration_ns: execution_duration.as_nanos().min(u64::MAX as u128) as u64,
            workspace_prefix: path_to_slash(&workspace_prefix)?,
            empty_dirs,
            modes,
        };
        let description = format_artifact_description(&task_name, source, &manifest)?;
        let change_id = artifact_change_id(&key, store.change_id_length());

        let existing = if let Some(resolved) = repo.resolve_change_id(&change_id).await? {
            let mut commits = Vec::new();
            for (_, commit_id) in resolved.visible_with_offsets() {
                let commit = store.get_commit_async(commit_id).await?;
                if is_artifact_commit_for_key(&repo, &commit, &key) {
                    commits.push(commit);
                }
            }
            commits
        } else {
            Vec::new()
        };

        // If an identical visible artifact commit already exists for this key, keep it as-is.
        if existing.len() == 1
            && existing[0].tree().tree_ids_and_labels() == tree.tree_ids_and_labels()
            && existing[0].description() == description
        {
            return Ok(());
        }

        let mut tx = repo.start_transaction();
        for old in &existing {
            tx.repo_mut().record_abandoned_commit(old);
        }
        if !existing.is_empty() {
            tx.repo_mut().rebase_descendants().await?;
        }

        let detached = tx
            .repo_mut()
            .new_commit(vec![store.root_commit_id().clone()], tree.clone())
            .set_change_id(change_id.clone())
            .set_description(description.clone())
            .set_sign_behavior(SignBehavior::Drop)
            .detach();
        let preview = detached.write_hidden().await?;
        if tx.repo().index().has_id(preview.id()).await? {
            // Guard against an identical commit id already present in the index
            // (for example, re-storing within the same millisecond after removal).
            let mut committer = detached.committer().clone();
            committer.timestamp.timestamp.0 = committer.timestamp.timestamp.0.saturating_add(1);
            tx.repo_mut()
                .new_commit(vec![store.root_commit_id().clone()], tree)
                .set_change_id(change_id)
                .set_description(description)
                .set_committer(committer)
                .set_sign_behavior(SignBehavior::Drop)
                .write()
                .await?;
        } else {
            tx.repo_mut().add_head(&preview).await?;
        }

        let clean_name: String = task_name
            .chars()
            .map(|ch| if ch == '\r' || ch == '\n' { ' ' } else { ch })
            .collect();
        tx.commit(format!("mise: store task artifact {clean_name}"))
            .await?;
        Ok(())
    }

    async fn materialize_commit_tree(
        repo: &ReadonlyRepo,
        commit: &Commit,
        manifest: &JjArtifactManifest,
        staging_dir: &Path,
    ) -> Result<()> {
        let store = repo.store();
        let tree = commit.tree();
        if tree.has_conflict() {
            bail!("JJ task artifact tree contains conflicts");
        }
        let prefix = if manifest.workspace_prefix.is_empty() {
            None
        } else {
            Some(RepoPathBuf::from_internal_string(
                &manifest.workspace_prefix,
            )?)
        };

        let mut entries = tree.entries();
        while let Some((repo_path, value)) = entries.next().await {
            let value = value?;
            let Some(tree_value) = value.into_resolved().map_err(|_| {
                eyre!(
                    "JJ task artifact entry {} has an unresolved conflict",
                    repo_path.as_internal_file_string()
                )
            })?
            else {
                continue;
            };
            let rel_repo_path = match &prefix {
                Some(prefix) => repo_path.strip_prefix(prefix).ok_or_else(|| {
                    eyre!(
                        "JJ task artifact path {} lies outside workspace prefix {}",
                        repo_path.as_internal_file_string(),
                        prefix.as_internal_file_string()
                    )
                })?,
                None => repo_path.as_ref(),
            };
            let rel = repo_path_to_rel_path(rel_repo_path)?;
            ensure_safe_relative(&rel)?;
            ensure_no_symlink_ancestors(staging_dir, &rel)?;
            let dest = staging_dir.join(&rel);
            if let Some(parent) = dest.parent() {
                file::create_dir_all(parent)?;
            }

            match tree_value {
                TreeValue::File { id, executable, .. } => {
                    let mut reader = store.read_file(&repo_path, &id).await?;
                    let out = File::create(&dest)?;
                    let mut writer = AllowStdIo::new(out);
                    async_copy(&mut reader, &mut writer).await?;
                    let rel_key = path_to_slash(&rel)?;
                    let mode = manifest
                        .modes
                        .get(&rel_key)
                        .copied()
                        .unwrap_or(if executable {
                            DEFAULT_EXEC_MODE
                        } else {
                            DEFAULT_FILE_MODE
                        })
                        & PORTABLE_MODE_MASK;
                    set_file_mode(&dest, mode, executable)?;
                }
                TreeValue::Symlink(id) => {
                    let target = store.read_symlink(&repo_path, &id).await?;
                    file::make_symlink(Path::new(&target), &dest)?;
                }
                TreeValue::Tree(_) | TreeValue::GitSubmodule(_) => {
                    bail!(
                        "unsupported JJ task artifact tree entry at {}",
                        repo_path.as_internal_file_string()
                    );
                }
            }
        }

        for dir in &manifest.empty_dirs {
            let rel = PathBuf::from(dir);
            ensure_safe_relative(&rel)?;
            ensure_no_symlink_ancestors(staging_dir, &rel)?;
            file::create_dir_all(staging_dir.join(&rel))?;
        }
        Ok(())
    }

    fn join_repo_path(workspace_prefix: &Path, rel: &Path) -> Result<RepoPathBuf> {
        ensure_safe_relative(rel)?;
        let combined = if workspace_prefix.as_os_str().is_empty() {
            rel.to_path_buf()
        } else {
            workspace_prefix.join(rel)
        };
        let slash = path_to_slash(&combined)?;
        RepoPathBuf::from_internal_string(slash)
            .map_err(|err| eyre!("invalid JJ repo path for {}: {err}", combined.display()))
    }

    fn path_to_slash(path: &Path) -> Result<String> {
        let mut parts = Vec::new();
        for component in path.components() {
            match component {
                Component::Normal(part) => {
                    let part = part
                        .to_str()
                        .ok_or_else(|| eyre!("path {} is not valid UTF-8", path.display()))?;
                    if part.contains(['/', '\\', '\0']) {
                        bail!("invalid path component in {}", path.display());
                    }
                    parts.push(part);
                }
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    bail!("path {} must be a safe relative path", path.display());
                }
            }
        }
        Ok(parts.join("/"))
    }

    fn repo_path_to_rel_path(path: &RepoPath) -> Result<PathBuf> {
        let mut result = PathBuf::new();
        for component in path.components() {
            let part = component
                .to_fs_name()
                .map_err(|err| eyre!("invalid JJ repo path component: {err}"))?;
            result.push(part);
        }
        Ok(result)
    }

    fn read_symlink_utf8(path: &Path) -> Result<String> {
        let target = fs::read_link(path)?;
        target
            .into_os_string()
            .into_string()
            .map_err(|_| eyre!("symlink target for {} must be valid UTF-8", path.display()))
    }

    fn ensure_safe_relative(path: &Path) -> Result<()> {
        if path.as_os_str().is_empty() || path.is_absolute() {
            bail!("path must be a non-empty relative path");
        }
        if path.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        }) {
            bail!("path must not escape the task directory");
        }
        if !path.components().any(|c| matches!(c, Component::Normal(_))) {
            bail!("path must identify an output beneath the task directory");
        }
        Ok(())
    }

    fn ensure_no_symlink_ancestors(root: &Path, rel: &Path) -> Result<()> {
        let mut current = root.to_path_buf();
        let component_count = rel.components().count();
        for component in rel.components().take(component_count.saturating_sub(1)) {
            current.push(component);
            match fs::symlink_metadata(&current) {
                Ok(metadata) if metadata.file_type().is_symlink() => {
                    bail!(
                        "output path {} traverses symlink ancestor {}",
                        rel.display(),
                        current.display()
                    );
                }
                Ok(_) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    fn metadata_mode(metadata: &fs::Metadata) -> u32 {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode()
    }

    #[cfg(not(unix))]
    fn metadata_mode(metadata: &fs::Metadata) -> u32 {
        if metadata.permissions().readonly() {
            0o444
        } else {
            DEFAULT_FILE_MODE
        }
    }

    #[cfg(unix)]
    fn set_file_mode(path: &Path, mode: u32, _executable: bool) -> Result<()> {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
        Ok(())
    }

    #[cfg(not(unix))]
    fn set_file_mode(path: &Path, mode: u32, _executable: bool) -> Result<()> {
        let mut perms = fs::metadata(path)?.permissions();
        perms.set_readonly(mode & 0o222 == 0);
        fs::set_permissions(path, perms)?;
        Ok(())
    }
}

#[cfg(not(feature = "jj"))]
mod imp {
    use super::*;

    pub(crate) struct JjTaskCacheStore;

    impl JjTaskCacheStore {
        pub(crate) fn open(_task_root: &Path) -> Result<Self> {
            bail!("MISE_TASK_CACHE_STORE=jj requires mise built with the `jj` feature")
        }

        pub(crate) async fn inspect(&self, _key: &str) -> Result<TaskCacheStoreExplanation> {
            bail!("MISE_TASK_CACHE_STORE=jj requires mise built with the `jj` feature")
        }

        pub(crate) async fn capture_source(&self, _output_roots: &[PathBuf]) -> Result<()> {
            bail!("MISE_TASK_CACHE_STORE=jj requires mise built with the `jj` feature")
        }

        pub(crate) async fn current_manifest(&self, _key: &str) -> Result<Option<CacheManifest>> {
            bail!("MISE_TASK_CACHE_STORE=jj requires mise built with the `jj` feature")
        }

        pub(crate) async fn materialize(
            &self,
            _key: &str,
            _staging_dir: &Path,
        ) -> Result<Option<CacheManifest>> {
            bail!("MISE_TASK_CACHE_STORE=jj requires mise built with the `jj` feature")
        }

        pub(crate) async fn store(&self, request: JjStoreRequest<'_>) -> Result<()> {
            let JjStoreRequest {
                key,
                task_name,
                task_identity,
                task_root,
                roots,
                output,
                execution_duration,
                output_matcher,
                pruner,
            } = request;
            let _ = (
                task_identity,
                task_root,
                roots,
                output,
                execution_duration,
                output_matcher,
                pruner,
            );
            bail!(
                "MISE_TASK_CACHE_STORE=jj requires mise built with the `jj` feature \
                 (cannot store task {task_name} key {key})"
            )
        }

        pub(crate) async fn remove(&self, _key: &str) -> Result<()> {
            bail!("MISE_TASK_CACHE_STORE=jj requires mise built with the `jj` feature")
        }
    }
}

pub(crate) use imp::JjTaskCacheStore;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn store_kind_parses_defaults_jj_and_rejects_unknown() {
        assert_eq!(
            TaskCacheStoreKind::parse(None).unwrap(),
            TaskCacheStoreKind::Local
        );
        assert_eq!(
            TaskCacheStoreKind::parse(Some("")).unwrap(),
            TaskCacheStoreKind::Local
        );
        assert_eq!(
            TaskCacheStoreKind::parse(Some("local")).unwrap(),
            TaskCacheStoreKind::Local
        );
        assert_eq!(
            TaskCacheStoreKind::parse(Some("jj")).unwrap(),
            TaskCacheStoreKind::Jj
        );
        assert!(TaskCacheStoreKind::parse(Some("s3")).is_err());
    }
}

#[cfg(all(test, feature = "jj"))]
mod jj_tests {
    use super::imp::*;
    use super::*;
    use crate::task::task_cache::CACHE_FORMAT_VERSION;
    use crate::task::task_source_checker::{DirPruner, build_output_matcher};
    use std::fs;
    use std::process::Command;
    use std::time::Duration;

    fn jj_run(dir: &Path, args: &[&str]) -> String {
        let output = Command::new("jj")
            .current_dir(dir)
            .env("JJ_USER", "Mise Test")
            .env("JJ_EMAIL", "test@example.com")
            .args(["--no-pager", "--color=never"])
            .args(args)
            .output()
            .expect("spawn jj");
        assert!(
            output.status.success(),
            "jj {args:?} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    }

    fn init_jj_workspace() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        jj_run(dir.path(), &["git", "init", "--no-colocate", "."]);
        assert!(!dir.path().join(".git").exists());
        fs::write(dir.path().join(".gitignore"), "/dist/\n/packages/*/dist/\n").unwrap();
        dir
    }

    fn current_commit(dir: &Path) -> String {
        jj_run(dir, &["log", "-r", "@", "--no-graph", "-T", "commit_id"])
            .trim()
            .to_string()
    }

    fn current_change(dir: &Path) -> String {
        jj_run(dir, &["log", "-r", "@", "--no-graph", "-T", "change_id"])
            .trim()
            .to_string()
    }

    #[test]
    fn description_round_trips_and_rejects_mismatched_key() {
        let source = JjSourceIdentity {
            commit_id: "a".repeat(40),
            change_id: "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz".to_string(),
        };
        let manifest = JjArtifactManifest {
            format: CACHE_FORMAT_VERSION,
            key: "deadbeef".to_string(),
            task_identity: "task-id".to_string(),
            roots: vec!["dist".to_string()],
            output: vec![
                TaskCacheOutput::Stdout("line 1\nwith newline".to_string()),
                TaskCacheOutput::Stderr("warn".to_string()),
            ],
            restored_bytes: 42,
            execution_duration_ns: 123,
            workspace_prefix: String::new(),
            empty_dirs: vec!["dist/empty".to_string()],
            modes: std::collections::BTreeMap::from([("dist/secret".to_string(), 0o600)]),
        };
        let desc = format_artifact_description("build\napp", &source, &manifest).unwrap();
        assert!(desc.starts_with("private: mise task artifact build app\n"));
        let parsed = parse_artifact_description(&desc).unwrap();
        assert_eq!(parsed.key, "deadbeef");
        assert_eq!(parsed.source_commit, source.commit_id);
        assert_eq!(parsed.source_change, source.change_id);
        assert_eq!(parsed.manifest, manifest);

        let tampered = desc.replace("Mise-Cache-Key: deadbeef", "Mise-Cache-Key: cafebabe");
        assert!(parse_artifact_description(&tampered).is_err());
    }

    #[tokio::test]
    async fn jj_store_round_trips_tree_permissions_symlinks_rewrites_and_cold_restore() {
        let temp = init_jj_workspace();
        let root = temp.path();

        fs::write(root.join("input"), "one\n").unwrap();
        let source_commit = current_commit(root);
        let source_change = current_change(root);

        fs::create_dir_all(root.join("dist/empty")).unwrap();
        fs::write(root.join("dist/tool"), "one\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(root.join("dist/tool"), fs::Permissions::from_mode(0o755)).unwrap();
        }
        crate::file::make_symlink(Path::new("tool"), &root.join("dist/current")).unwrap();

        let store = JjTaskCacheStore::open(root).unwrap();
        let key1 = "1".repeat(64);

        // Before storing, inspect reports kind=jj and revision=None.
        let before = store.inspect(&key1).await.unwrap();
        assert_eq!(before.kind, "jj");
        assert_eq!(before.revision, None);
        assert_eq!(before.source_commit, None);
        assert_eq!(before.source_change, None);

        let patterns = vec!["dist".to_string()];
        let matcher = build_output_matcher(root, &patterns).unwrap();
        let pruner = DirPruner::for_outputs(root, &patterns);
        let roots = vec![PathBuf::from("dist")];

        store.capture_source(&roots).await.unwrap();
        let output1 = [TaskCacheOutput::Stdout("built one".to_string())];
        store
            .store(JjStoreRequest {
                key: &key1,
                task_name: "build",
                task_identity: "id-build",
                task_root: root,
                roots: &roots,
                output: &output1,
                execution_duration: Duration::from_millis(5),
                output_matcher: &matcher,
                pruner: &pruner,
            })
            .await
            .unwrap();

        let entry1 = store.inspect(&key1).await.unwrap();
        assert_eq!(entry1.kind, "jj");
        assert_eq!(
            entry1.source_commit.as_deref(),
            Some(source_commit.as_str())
        );
        assert_eq!(
            entry1.source_change.as_deref(),
            Some(source_change.as_str())
        );
        let rev1 = entry1.revision.clone().expect("revision must be present");

        // Revision tree holds only declared files at workspace paths and is outside @ ancestry.
        assert_eq!(
            jj_run(root, &["file", "show", "-r", &rev1, "dist/tool"]),
            "one\n"
        );
        let mut files: Vec<_> = jj_run(root, &["file", "list", "-r", &rev1])
            .lines()
            .map(str::to_string)
            .collect();
        files.sort();
        assert_eq!(files, vec!["dist/current", "dist/tool"]);
        assert_eq!(current_commit(root), source_commit);
        assert!(!jj_run(root, &["file", "list", "-r", "@"]).contains("dist/tool"));
        assert!(
            jj_run(
                root,
                &[
                    "log",
                    "-r",
                    &format!("ancestors(@) & {rev1}"),
                    "--no-graph",
                    "-T",
                    "commit_id",
                ]
            )
            .trim()
            .is_empty()
        );

        // Cold restore using a brand-new JjTaskCacheStore instance into a fresh staging dir.
        let cold_store = JjTaskCacheStore::open(root).unwrap();
        let staging = tempfile::tempdir().unwrap();
        let restored = cold_store
            .materialize(&key1, staging.path())
            .await
            .unwrap()
            .expect("cold entry must exist");
        assert_eq!(restored.key, key1);
        assert_eq!(restored.roots, vec![PathBuf::from("dist")]);
        assert_eq!(
            restored.output,
            vec![TaskCacheOutput::Stdout("built one".to_string())]
        );
        assert_eq!(
            fs::read_to_string(staging.path().join("dist/tool")).unwrap(),
            "one\n"
        );
        assert!(staging.path().join("dist/empty").is_dir());
        assert_eq!(
            fs::read_link(staging.path().join("dist/current")).unwrap(),
            PathBuf::from("tool")
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(staging.path().join("dist/tool"))
                .unwrap()
                .permissions()
                .mode();
            assert_ne!(mode & 0o111, 0, "dist/tool must be executable");
        }

        // Same change, rewritten content -> distinct key & revision, same change_id, earlier rev intact.
        fs::write(root.join("input"), "two\n").unwrap();
        // Deliberately do NOT run `jj` first: capture_source must snapshot truthfully.
        fs::write(root.join("dist/tool"), "two\n").unwrap();
        let store2 = JjTaskCacheStore::open(root).unwrap();
        store2.capture_source(&roots).await.unwrap();
        let second_commit = current_commit(root);
        assert_eq!(current_change(root), source_change);
        assert_ne!(second_commit, source_commit);

        let key2 = "2".repeat(64);
        store2
            .store(JjStoreRequest {
                key: &key2,
                task_name: "build",
                task_identity: "id-build",
                task_root: root,
                roots: &roots,
                output: &[],
                execution_duration: Duration::from_millis(5),
                output_matcher: &matcher,
                pruner: &pruner,
            })
            .await
            .unwrap();
        let entry2 = store2.inspect(&key2).await.unwrap();
        assert_eq!(
            entry2.source_commit.as_deref(),
            Some(second_commit.as_str())
        );
        assert_eq!(
            entry2.source_change.as_deref(),
            Some(source_change.as_str())
        );
        assert_ne!(entry2.revision, entry1.revision);
        assert_eq!(
            jj_run(root, &["file", "show", "-r", &rev1, "dist/tool"]),
            "one\n"
        );

        // Removing key2 makes it disappear while keeping key1 intact.
        store2.remove(&key2).await.unwrap();
        assert_eq!(store2.inspect(&key2).await.unwrap().revision, None);
        assert_eq!(store2.inspect(&key1).await.unwrap().revision, Some(rev1));
    }

    #[tokio::test]
    async fn jj_store_handles_nested_task_directory_and_result_only_entries() {
        let temp = init_jj_workspace();
        let root = temp.path();
        let pkg = root.join("packages/app");
        fs::create_dir_all(pkg.join("dist")).unwrap();
        fs::write(pkg.join("input"), "nested\n").unwrap();
        fs::write(pkg.join("dist/out.txt"), "hello\n").unwrap();
        let source_commit = current_commit(root);

        let store = JjTaskCacheStore::open(&pkg).unwrap();
        let patterns = vec!["dist".to_string()];
        let matcher = build_output_matcher(&pkg, &patterns).unwrap();
        let pruner = DirPruner::for_outputs(&pkg, &patterns);
        let roots = vec![PathBuf::from("dist")];
        let key = "3".repeat(64);

        store.capture_source(&roots).await.unwrap();
        store
            .store(JjStoreRequest {
                key: &key,
                task_name: "pkg:build",
                task_identity: "id-pkg",
                task_root: &pkg,
                roots: &roots,
                output: &[],
                execution_duration: Duration::from_millis(1),
                output_matcher: &matcher,
                pruner: &pruner,
            })
            .await
            .unwrap();

        let entry = store.inspect(&key).await.unwrap();
        assert_eq!(entry.source_commit.as_deref(), Some(source_commit.as_str()));
        let rev = entry.revision.unwrap();
        assert_eq!(
            jj_run(
                root,
                &["file", "show", "-r", &rev, "packages/app/dist/out.txt"]
            ),
            "hello\n"
        );

        let staging = tempfile::tempdir().unwrap();
        store
            .materialize(&key, staging.path())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            fs::read_to_string(staging.path().join("dist/out.txt")).unwrap(),
            "hello\n"
        );

        // Result-only entry (outputs = []) stores an empty tree and replays output logs.
        let empty_key = "4".repeat(64);
        let empty_patterns: Vec<String> = Vec::new();
        let empty_matcher = build_output_matcher(&pkg, &empty_patterns).unwrap();
        let empty_pruner = DirPruner::for_outputs(&pkg, &empty_patterns);
        let empty_output = [TaskCacheOutput::Stdout("ok".to_string())];
        store
            .store(JjStoreRequest {
                key: &empty_key,
                task_name: "pkg:check",
                task_identity: "id-check",
                task_root: &pkg,
                roots: &[],
                output: &empty_output,
                execution_duration: Duration::from_millis(2),
                output_matcher: &empty_matcher,
                pruner: &empty_pruner,
            })
            .await
            .unwrap();
        let empty_rev = store.inspect(&empty_key).await.unwrap().revision.unwrap();
        assert!(
            jj_run(root, &["file", "list", "-r", &empty_rev])
                .trim()
                .is_empty()
        );
        let manifest = store.current_manifest(&empty_key).await.unwrap().unwrap();
        assert!(manifest.roots.is_empty());
        assert_eq!(
            manifest.output,
            vec![TaskCacheOutput::Stdout("ok".to_string())]
        );
    }
}
