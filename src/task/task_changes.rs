use crate::config::{Config, Settings};
use crate::dirs;
use crate::file;
use crate::hash;
use crate::rand::random_string;
use crate::task::task_source_checker::{
    DirPruner, TaskCacheInputs, build_output_matcher, expand_enumeration_patterns,
    glob_has_entries, glob_walk_pruned, is_glob_pattern, is_output, output_glob_patterns,
    symlink_walk_error_path, task_cache_inputs, task_cwd,
};
use crate::task::{Task, TaskRunPhase};
use eyre::Result;
use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

const CHANGES_BASELINE_VERSION: u8 = 1;

/// Input and output differences for a task invocation compared against the
/// last successful baseline of that same invocation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskChanges {
    pub sources: TaskSourceChanges,
    pub outputs: TaskOutputChanges,
    pub environment: Vec<String>,
}

impl TaskChanges {
    pub fn is_empty(&self) -> bool {
        self.sources.is_empty() && self.outputs.is_empty() && self.environment.is_empty()
    }
}

/// Source file additions, modifications, and removals relative to the task root.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskSourceChanges {
    pub added: Vec<String>,
    pub modified: Vec<String>,
    pub removed: Vec<String>,
}

impl TaskSourceChanges {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.modified.is_empty() && self.removed.is_empty()
    }
}

/// Declared output paths or patterns missing from the working tree.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskOutputChanges {
    pub missing: Vec<String>,
}

impl TaskOutputChanges {
    pub fn is_empty(&self) -> bool {
        self.missing.is_empty()
    }
}

/// Pre-run input fingerprint for a task invocation, persisted after a
/// successful run or artifact restore so future runs and cache explanations can
/// compute exact deltas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskInvocationSnapshot {
    root: PathBuf,
    sources: BTreeMap<String, String>,
    environment: BTreeMap<String, Option<String>>,
}

impl TaskInvocationSnapshot {
    /// Persist this snapshot along with the outputs currently present on disk
    /// as the last successful baseline for `task`.
    pub fn save_baseline(&self, task: &Task) -> Result<()> {
        let path = changes_baseline_path(task, &self.root);
        self.save_baseline_to(task, &path)
    }

    fn save_baseline_to(&self, task: &Task, path: &Path) -> Result<()> {
        let outputs = collect_existing_outputs(task, &self.root)?;
        let baseline = TaskChangesBaseline {
            version: CHANGES_BASELINE_VERSION,
            sources: self.sources.clone(),
            outputs,
            environment: self.environment.clone(),
        };
        save_baseline_file(path, &baseline)
    }
}

/// Computed change report paired with the pre-run snapshot that should advance
/// the baseline once this invocation succeeds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskInvocationChanges {
    snapshot: TaskInvocationSnapshot,
    changes: Option<TaskChanges>,
}

impl TaskInvocationChanges {
    /// Returns the diff against the previous successful baseline, or `None`
    /// when no baseline exists yet (cold invocation).
    pub fn changes(&self) -> Option<&TaskChanges> {
        self.changes.as_ref()
    }

    /// Consumes this handle and returns the diff against the previous
    /// successful baseline, or `None` when no baseline exists yet.
    pub fn into_changes(self) -> Option<TaskChanges> {
        self.changes
    }

    /// Persist this invocation's pre-run input snapshot and post-run outputs as
    /// the new baseline after a successful run or cache restore.
    pub fn save_baseline(&self, task: &Task) -> Result<()> {
        self.snapshot.save_baseline(task)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct TaskChangesBaseline {
    version: u8,
    sources: BTreeMap<String, String>,
    outputs: Vec<String>,
    environment: BTreeMap<String, Option<String>>,
}

/// Computes `blake3:<hex>` digests for every environment variable that feeds
/// `task` (declared task env plus `cache.env`), without ever retaining values.
pub fn environment_digests(
    task: &Task,
    resolved_env: &BTreeMap<String, String>,
    declared_env: &[(String, String)],
) -> BTreeMap<String, Option<String>> {
    let mut environment = declared_env
        .iter()
        .map(|(key, _)| (key.clone(), env_value_digest(resolved_env, key)))
        .collect::<BTreeMap<_, _>>();
    if let Some(cache_config) = &task.cache {
        for key in &cache_config.env {
            environment.insert(key.clone(), env_value_digest(resolved_env, key));
        }
    }
    environment
}

fn env_value_digest(env: &BTreeMap<String, String>, key: &str) -> Option<String> {
    env.get(key)
        .map(|value| format!("blake3:{}", hash::hash_blake3_to_str(value)))
}

/// Builds a [`TaskInvocationChanges`] directly from an already-completed source
/// scan ([`TaskCacheInputs`]), avoiding a second filesystem walk.
pub(crate) fn from_cache_inputs(
    task: &Task,
    root: &Path,
    inputs: &TaskCacheInputs,
    environment: BTreeMap<String, Option<String>>,
) -> TaskInvocationChanges {
    let baseline_path = changes_baseline_path(task, root);
    from_cache_inputs_with_baseline_path(task, root, inputs, environment, &baseline_path)
}

fn from_cache_inputs_with_baseline_path(
    task: &Task,
    root: &Path,
    inputs: &TaskCacheInputs,
    environment: BTreeMap<String, Option<String>>,
    baseline_path: &Path,
) -> TaskInvocationChanges {
    let sources = inputs
        .source_paths
        .iter()
        .zip(inputs.content_hashes.iter())
        .map(|(path, content_hash)| (display_relative_path(path), content_hash.clone()))
        .collect::<BTreeMap<_, _>>();
    let snapshot = TaskInvocationSnapshot {
        root: root.to_path_buf(),
        sources,
        environment,
    };
    let changes = load_baseline_file(baseline_path)
        .map(|baseline| compare_snapshot(task, &snapshot, &baseline));
    TaskInvocationChanges { snapshot, changes }
}

/// Computes content-based invocation changes when artifact caching is disabled
/// (or for any consumer that needs `$mise.task.changes` independently of the
/// artifact cache).
///
/// Returns `Ok(None)` when the task declares no sources, when content-based
/// source freshness is disabled, or when no source files can be scanned.
pub async fn compute_task_changes(
    task: &Task,
    config: &Arc<Config>,
    resolved_env: &BTreeMap<String, String>,
    declared_env: &[(String, String)],
    persist_content_hash_cache: bool,
) -> Result<Option<TaskInvocationChanges>> {
    if task.sources.is_empty() || !Settings::get().task.source_freshness_hash_contents {
        return Ok(None);
    }
    let root = task_cwd(task, config).await?;
    let Some(inputs) = task_cache_inputs(task, config, persist_content_hash_cache).await? else {
        return Ok(None);
    };
    let environment = environment_digests(task, resolved_env, declared_env);
    Ok(Some(from_cache_inputs(task, &root, &inputs, environment)))
}

fn compare_snapshot(
    task: &Task,
    current: &TaskInvocationSnapshot,
    baseline: &TaskChangesBaseline,
) -> TaskChanges {
    let mut added = Vec::new();
    let mut modified = Vec::new();
    let mut removed = Vec::new();

    for (path, current_hash) in &current.sources {
        match baseline.sources.get(path) {
            None => added.push(path.clone()),
            Some(previous_hash) if previous_hash != current_hash => modified.push(path.clone()),
            Some(_) => {}
        }
    }
    for path in baseline.sources.keys() {
        if !current.sources.contains_key(path) {
            removed.push(path.clone());
        }
    }

    let missing = missing_outputs(task, &current.root, &baseline.outputs).unwrap_or_default();

    let mut env_keys = BTreeSet::new();
    env_keys.extend(baseline.environment.keys());
    env_keys.extend(current.environment.keys());
    let environment = env_keys
        .into_iter()
        .filter(|key| baseline.environment.get(*key) != current.environment.get(*key))
        .cloned()
        .collect();

    TaskChanges {
        sources: TaskSourceChanges {
            added,
            modified,
            removed,
        },
        outputs: TaskOutputChanges { missing },
        environment,
    }
}

fn changes_baseline_path(task: &Task, root: &Path) -> PathBuf {
    dirs::STATE
        .join("task-sources")
        .join(format!("{}-changes", changes_baseline_key(task, root)))
}

/// Stable per-invocation baseline key.
///
/// Includes `task.args` so invocations such as `build alpha` and `build beta`
/// maintain independent baselines, while excluding environment values, source
/// contents, and cache keys so changes in those inputs compare against the
/// previous successful baseline rather than appearing cold.
fn changes_baseline_key(task: &Task, root: &Path) -> String {
    let mut hasher = blake3::Hasher::new();
    let mut push = |tag: &[u8], bytes: &[u8]| {
        hasher.update(tag);
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    };
    push(b"v", &[CHANGES_BASELINE_VERSION]);
    push(b"root", root.as_os_str().as_encoded_bytes());
    push(b"name", task.name.as_bytes());
    let phase = match task.run_phase {
        TaskRunPhase::Normal => b"normal".as_slice(),
        TaskRunPhase::Post => b"post".as_slice(),
        TaskRunPhase::Script => b"script".as_slice(),
    };
    push(b"phase", phase);
    push(b"global", &[u8::from(task.global)]);
    push(b"argc", &(task.args.len() as u64).to_le_bytes());
    for arg in &task.args {
        push(b"arg", arg.as_bytes());
    }
    let config_sources = task.config_sources();
    push(b"cfgc", &(config_sources.len() as u64).to_le_bytes());
    for source in config_sources {
        push(b"cfg", source.as_os_str().as_encoded_bytes());
    }
    if let Ok(run_json) = serde_json::to_vec(task.run()) {
        push(b"run", &run_json);
    }
    if let Some(file) = &task.file {
        push(b"file", file.as_os_str().as_encoded_bytes());
    }
    if let Some(shell) = &task.shell {
        push(b"shell", shell.as_bytes());
    }
    push(b"srcc", &(task.sources.len() as u64).to_le_bytes());
    for source in &task.sources {
        push(b"src", source.as_bytes());
    }
    let outputs = task.outputs.patterns();
    push(b"outc", &(outputs.len() as u64).to_le_bytes());
    for output in &outputs {
        push(b"out", output.as_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

fn load_baseline_file(path: &Path) -> Option<TaskChangesBaseline> {
    let baseline = (|| -> Result<TaskChangesBaseline> {
        let mut zlib = ZlibDecoder::new(File::open(path)?);
        let mut bytes = Vec::new();
        zlib.read_to_end(&mut bytes)?;
        Ok(rmp_serde::from_slice(&bytes)?)
    })()
    .ok()?;
    (baseline.version == CHANGES_BASELINE_VERSION).then_some(baseline)
}

fn save_baseline_file(path: &Path, baseline: &TaskChangesBaseline) -> Result<()> {
    if let Some(parent) = path.parent() {
        file::create_dir_all(parent)?;
    }
    let partial = path.with_extension(format!("part-{}", random_string(8)));
    {
        let mut zlib = ZlibEncoder::new(File::create(&partial)?, Compression::fast());
        zlib.write_all(&rmp_serde::to_vec_named(baseline)?)?;
        zlib.finish()?;
    }
    file::rename(partial, path)?;
    Ok(())
}

fn resolve_task_path(root: &Path, path: impl AsRef<Path>) -> PathBuf {
    let path = path.as_ref();
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        root.join(path)
    }
}

fn display_relative_path(path: &Path) -> String {
    let normalized: PathBuf = path
        .components()
        .filter(|component| !matches!(component, Component::CurDir))
        .collect();
    let display = if normalized.as_os_str().is_empty() {
        path
    } else {
        normalized.as_path()
    };
    display.to_string_lossy().into_owned()
}

fn output_entry_label(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    display_relative_path(rel)
}

fn collect_existing_outputs(task: &Task, root: &Path) -> Result<Vec<String>> {
    let patterns = task.outputs.patterns();
    if patterns.is_empty() {
        return Ok(Vec::new());
    }
    let matcher = build_output_matcher(root, &patterns)?;
    let pruner = DirPruner::for_outputs(root, &patterns);
    let mut existing = BTreeSet::new();

    let mut record_path = |abs: &Path| -> Result<()> {
        let Ok(metadata) = fs::symlink_metadata(abs) else {
            return Ok(());
        };
        if metadata.file_type().is_symlink() || !metadata.is_dir() {
            if is_output(&matcher, abs, false) {
                existing.insert(output_entry_label(root, abs));
            }
            return Ok(());
        }
        let mut found_leaf = false;
        for entry in pruner.walk_dir(abs, false) {
            let entry = match entry {
                Ok(entry) => entry,
                Err(err) => {
                    if let Some(path) = symlink_walk_error_path(&err)
                        && is_output(&matcher, path, false)
                    {
                        existing.insert(output_entry_label(root, path));
                        found_leaf = true;
                    }
                    continue;
                }
            };
            let entry_path = entry.path();
            if entry_path == abs {
                continue;
            }
            let is_dir = entry.file_type().is_dir();
            if !is_dir && is_output(&matcher, entry_path, false) {
                existing.insert(output_entry_label(root, entry_path));
                found_leaf = true;
            }
        }
        if !found_leaf && is_output(&matcher, abs, true) {
            existing.insert(output_entry_label(root, abs));
        }
        Ok(())
    };

    for pattern in output_glob_patterns(&patterns) {
        if is_glob_pattern(&pattern) {
            for expanded in expand_enumeration_patterns(&pattern)? {
                let full = resolve_task_path(root, expanded);
                let mut walker = glob_walk_pruned(&full, false, &pruner)?;
                for entry in walker.by_ref() {
                    let path = match entry {
                        Ok(entry) => entry.into_path(),
                        Err(err) => match symlink_walk_error_path(&err) {
                            Some(path) => path.to_path_buf(),
                            None => continue,
                        },
                    };
                    record_path(&path)?;
                }
            }
        } else {
            let abs = resolve_task_path(root, &pattern);
            record_path(&abs)?;
        }
    }

    Ok(existing.into_iter().collect())
}

fn missing_outputs(task: &Task, root: &Path, baseline_outputs: &[String]) -> Result<Vec<String>> {
    let patterns = task.outputs.patterns();
    if patterns.is_empty() {
        return Ok(Vec::new());
    }
    let matcher = build_output_matcher(root, &patterns)?;
    let pruner = DirPruner::for_outputs(root, &patterns);
    let mut missing = BTreeSet::new();
    let mut unmatched_globs = Vec::new();

    for pattern in output_glob_patterns(&patterns) {
        if is_glob_pattern(&pattern) {
            let mut glob_matched = false;
            for expanded in expand_enumeration_patterns(&pattern)? {
                let full = resolve_task_path(root, expanded);
                let mut walker = glob_walk_pruned(&full, false, &pruner)?;
                for entry in walker.by_ref() {
                    let path = match entry {
                        Ok(entry) => entry.into_path(),
                        Err(err) => match symlink_walk_error_path(&err) {
                            Some(path) => path.to_path_buf(),
                            None => continue,
                        },
                    };
                    let is_dir = fs::symlink_metadata(&path)
                        .map(|metadata| metadata.is_dir())
                        .unwrap_or(false);
                    if is_output(&matcher, &path, is_dir) {
                        glob_matched = true;
                        break;
                    }
                }
                if !glob_matched && walker.pruned() {
                    glob_matched = glob_has_entries(&full, true);
                }
                if glob_matched {
                    break;
                }
            }
            if !glob_matched {
                unmatched_globs.push(pattern);
            }
        } else {
            let abs = resolve_task_path(root, &pattern);
            if !is_output(&matcher, &abs, false) && !is_output(&matcher, &abs, true) {
                continue;
            }
            if fs::symlink_metadata(&abs).is_err() {
                missing.insert(output_entry_label(root, &abs));
            }
        }
    }

    let mut missing_from_baseline = Vec::new();
    for rel in baseline_outputs {
        let abs = resolve_task_path(root, rel);
        if !is_output(&matcher, &abs, false) && !is_output(&matcher, &abs, true) {
            continue;
        }
        if fs::symlink_metadata(&abs).is_err() {
            let covered_by_missing_ancestor = Path::new(rel)
                .ancestors()
                .skip(1)
                .filter(|ancestor| !ancestor.as_os_str().is_empty())
                .any(|ancestor| missing.contains(&display_relative_path(ancestor)));
            if !covered_by_missing_ancestor {
                missing.insert(rel.clone());
                missing_from_baseline.push(abs);
            }
        }
    }

    for glob in unmatched_globs {
        let covered_by_concrete = build_output_matcher(root, std::slice::from_ref(&glob))
            .ok()
            .is_some_and(|glob_matcher| {
                missing_from_baseline.iter().any(|path| {
                    is_output(&glob_matcher, path, false) || is_output(&glob_matcher, path, true)
                })
            });
        if !covered_by_concrete {
            missing.insert(glob);
        }
    }

    Ok(missing.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::task::task_sources::TaskOutputs;
    use std::time::{Duration, UNIX_EPOCH};

    fn make_task(args: &[&str], outputs: Vec<&str>, env_keys: &[&str]) -> Task {
        let mut task = Task {
            name: "build".to_string(),
            sources: vec!["src/*".to_string()],
            outputs: if outputs.is_empty() {
                TaskOutputs::NoFiles
            } else {
                TaskOutputs::Files(outputs.into_iter().map(str::to_string).collect())
            },
            args: args.iter().map(|arg| (*arg).to_string()).collect(),
            ..Default::default()
        };
        task.cache = Some(crate::task::TaskCacheConfig {
            enabled: true,
            env: env_keys.iter().map(|key| (*key).to_string()).collect(),
            ..Default::default()
        });
        task
    }

    fn scan_inputs(root: &Path, files: &[&str]) -> TaskCacheInputs {
        let mut source_paths = Vec::new();
        let mut content_hashes = Vec::new();
        for rel in files {
            let full = root.join(rel);
            source_paths.push(PathBuf::from(rel));
            content_hashes.push(hash::file_hash_blake3(&full, None).unwrap());
        }
        TaskCacheInputs {
            source_hash: String::new(),
            source_paths,
            content_hashes,
            root_identity: PathBuf::new(),
        }
    }

    #[test]
    fn cold_vs_clean_and_content_delta_with_backdated_and_touched_files() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let state = tempfile::tempdir().unwrap();
        fs::create_dir(root.join("src")).unwrap();
        fs::write(root.join("src/a"), "a\n").unwrap();
        fs::write(root.join("src/b"), "b\n").unwrap();
        fs::write(root.join("src/c"), "c\n").unwrap();
        fs::write(root.join("src/untouched"), "stable\n").unwrap();
        fs::write(root.join("result"), "alpha\n").unwrap();

        let task = make_task(&["alpha"], vec!["result"], &["MODE"]);
        let baseline_path = state
            .path()
            .join(format!("{}-changes", changes_baseline_key(&task, root)));
        let env = BTreeMap::from([("MODE".to_string(), "private-one".to_string())]);

        let cold = from_cache_inputs_with_baseline_path(
            &task,
            root,
            &scan_inputs(root, &["src/a", "src/b", "src/c", "src/untouched"]),
            environment_digests(&task, &env, &[]),
            &baseline_path,
        );
        assert_eq!(cold.changes(), None);
        // Dry-run/explain never writes the baseline.
        assert!(!baseline_path.exists());

        // Persist baseline after success.
        cold.snapshot
            .save_baseline_to(&task, &baseline_path)
            .unwrap();

        let clean = from_cache_inputs_with_baseline_path(
            &task,
            root,
            &scan_inputs(root, &["src/a", "src/b", "src/c", "src/untouched"]),
            environment_digests(&task, &env, &[]),
            &baseline_path,
        );
        assert_eq!(clean.changes(), Some(&TaskChanges::default()));

        // Same-size backdated edit, regular edit, deletion, addition, and content-preserving touch.
        fs::write(root.join("src/a"), "A\n").unwrap();
        let backdated = Some(UNIX_EPOCH + Duration::from_secs(978_307_200));
        file::set_times(&root.join("src/a"), backdated, backdated).unwrap();
        fs::write(root.join("src/b"), "B\n").unwrap();
        fs::remove_file(root.join("src/c")).unwrap();
        fs::write(root.join("src/new"), "d\n").unwrap();
        file::touch_file(&root.join("src/untouched")).unwrap();

        let delta = from_cache_inputs_with_baseline_path(
            &task,
            root,
            &scan_inputs(root, &["src/a", "src/b", "src/new", "src/untouched"]),
            environment_digests(&task, &env, &[]),
            &baseline_path,
        );
        assert_eq!(
            delta.changes(),
            Some(&TaskChanges {
                sources: TaskSourceChanges {
                    added: vec!["src/new".to_string()],
                    modified: vec!["src/a".to_string(), "src/b".to_string()],
                    removed: vec!["src/c".to_string()],
                },
                outputs: TaskOutputChanges { missing: vec![] },
                environment: vec![],
            })
        );
    }

    #[test]
    fn invocation_baseline_isolates_args_but_shares_across_env_values() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let state = tempfile::tempdir().unwrap();
        fs::create_dir(root.join("src")).unwrap();
        fs::write(root.join("src/a"), "v1\n").unwrap();
        fs::write(root.join("result"), "out\n").unwrap();

        let alpha = make_task(&["alpha"], vec!["result"], &["MODE"]);
        let beta = make_task(&["beta"], vec!["result"], &["MODE"]);
        let alpha_path = state
            .path()
            .join(format!("{}-changes", changes_baseline_key(&alpha, root)));
        let beta_path = state
            .path()
            .join(format!("{}-changes", changes_baseline_key(&beta, root)));
        assert_ne!(alpha_path, beta_path);

        let env_one = BTreeMap::from([("MODE".to_string(), "private-one".to_string())]);
        let env_two = BTreeMap::from([("MODE".to_string(), "private-two".to_string())]);

        // Alpha succeeds on v1.
        let alpha_run = from_cache_inputs_with_baseline_path(
            &alpha,
            root,
            &scan_inputs(root, &["src/a"]),
            environment_digests(&alpha, &env_one, &[]),
            &alpha_path,
        );
        alpha_run
            .snapshot
            .save_baseline_to(&alpha, &alpha_path)
            .unwrap();

        // Edit src/a to v2; beta is still cold.
        fs::write(root.join("src/a"), "v2\n").unwrap();
        let beta_cold = from_cache_inputs_with_baseline_path(
            &beta,
            root,
            &scan_inputs(root, &["src/a"]),
            environment_digests(&beta, &env_one, &[]),
            &beta_path,
        );
        assert_eq!(beta_cold.changes(), None);
        beta_cold
            .snapshot
            .save_baseline_to(&beta, &beta_path)
            .unwrap();

        // Alpha still sees src/a as modified relative to alpha's baseline.
        let alpha_after_beta = from_cache_inputs_with_baseline_path(
            &alpha,
            root,
            &scan_inputs(root, &["src/a"]),
            environment_digests(&alpha, &env_one, &[]),
            &alpha_path,
        );
        assert_eq!(
            alpha_after_beta.changes(),
            Some(&TaskChanges {
                sources: TaskSourceChanges {
                    added: vec![],
                    modified: vec!["src/a".to_string()],
                    removed: vec![],
                },
                outputs: TaskOutputChanges { missing: vec![] },
                environment: vec![],
            })
        );

        // Removing the output reports only missing outputs.
        fs::remove_file(root.join("result")).unwrap();
        let missing_out = from_cache_inputs_with_baseline_path(
            &beta,
            root,
            &scan_inputs(root, &["src/a"]),
            environment_digests(&beta, &env_one, &[]),
            &beta_path,
        );
        assert_eq!(
            missing_out.changes(),
            Some(&TaskChanges {
                sources: TaskSourceChanges::default(),
                outputs: TaskOutputChanges {
                    missing: vec!["result".to_string()],
                },
                environment: vec![],
            })
        );

        // Restoring the output and varying only MODE reports only environment key names.
        fs::write(root.join("result"), "out\n").unwrap();
        let env_only = from_cache_inputs_with_baseline_path(
            &beta,
            root,
            &scan_inputs(root, &["src/a"]),
            environment_digests(&beta, &env_two, &[]),
            &beta_path,
        );
        assert_eq!(
            env_only.changes(),
            Some(&TaskChanges {
                sources: TaskSourceChanges::default(),
                outputs: TaskOutputChanges::default(),
                environment: vec!["MODE".to_string()],
            })
        );

        // Neither the JSON output nor the persisted baseline file leaks env values.
        let json = serde_json::to_string(&env_only.changes()).unwrap();
        assert!(!json.contains("private-"));
        let raw_baseline = fs::read(&beta_path).unwrap();
        let raw_text = String::from_utf8_lossy(&raw_baseline);
        assert!(!raw_text.contains("private-"));

        // Unsetting a previously set environment variable also reports only the key name.
        let env_unset = from_cache_inputs_with_baseline_path(
            &beta,
            root,
            &scan_inputs(root, &["src/a"]),
            environment_digests(&beta, &BTreeMap::new(), &[]),
            &beta_path,
        );
        assert_eq!(
            env_unset.changes(),
            Some(&TaskChanges {
                sources: TaskSourceChanges::default(),
                outputs: TaskOutputChanges::default(),
                environment: vec!["MODE".to_string()],
            })
        );
    }

    #[test]
    fn corrupt_or_incompatible_baseline_falls_back_to_cold() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let state = tempfile::tempdir().unwrap();
        fs::create_dir(root.join("src")).unwrap();
        fs::write(root.join("src/a"), "a\n").unwrap();

        let task = make_task(&[], vec![], &[]);
        let baseline_path = state.path().join("bad-changes");
        fs::write(&baseline_path, b"not valid compressed msgpack").unwrap();

        let result = from_cache_inputs_with_baseline_path(
            &task,
            root,
            &scan_inputs(root, &["src/a"]),
            BTreeMap::new(),
            &baseline_path,
        );
        assert_eq!(result.changes(), None);
    }

    #[test]
    fn missing_outputs_handles_directories_globs_and_exclusions() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        fs::create_dir_all(root.join("dist")).unwrap();
        fs::write(root.join("dist/a.js"), "a").unwrap();
        fs::write(root.join("dist/b.js"), "b").unwrap();

        let glob_task = make_task(&[], vec!["dist/*.js"], &[]);
        let baseline = collect_existing_outputs(&glob_task, root).unwrap();
        assert_eq!(baseline, vec!["dist/a.js", "dist/b.js"]);

        fs::remove_file(root.join("dist/b.js")).unwrap();
        assert_eq!(
            missing_outputs(&glob_task, root, &baseline).unwrap(),
            vec!["dist/b.js"]
        );

        fs::remove_file(root.join("dist/a.js")).unwrap();
        assert_eq!(
            missing_outputs(&glob_task, root, &baseline).unwrap(),
            vec!["dist/a.js", "dist/b.js"]
        );

        // Removing a declared directory reports the directory rather than every child.
        fs::write(root.join("dist/a.js"), "a").unwrap();
        let dir_task = make_task(&[], vec!["dist"], &[]);
        let dir_baseline = collect_existing_outputs(&dir_task, root).unwrap();
        assert_eq!(dir_baseline, vec!["dist/a.js"]);
        fs::remove_dir_all(root.join("dist")).unwrap();
        assert_eq!(
            missing_outputs(&dir_task, root, &dir_baseline).unwrap(),
            vec!["dist"]
        );

        // Excluded static paths are not reported as missing.
        let excluded_task = make_task(&[], vec!["missing.txt", "!missing.txt"], &[]);
        assert!(
            missing_outputs(&excluded_task, root, &[])
                .unwrap()
                .is_empty()
        );
    }
}
