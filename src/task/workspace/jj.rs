use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use eyre::{Result, WrapErr, eyre};

pub(crate) const DEFAULT_BASE: &str = "@-";
pub(crate) const DEFAULT_HEAD: &str = "@";

/// Machine-readable template for `jj diff` that emits each changed path as a JSON string.
///
/// Renames emit both the old and new path (matching `git diff --no-renames`); copies emit only
/// the target path; additions, modifications, and deletions emit `self.path()`.
const DIFF_PATHS_TEMPLATE: &str = r#"if(self.status() == "renamed", json(self.source().path()) ++ "\n" ++ json(self.target().path()) ++ "\n", json(self.path()) ++ "\n")"#;

const COMMIT_ID_TEMPLATE: &str = r#"json(self.commit_id()) ++ "\n""#;

/// Which Jujutsu revisions are compared to discover changed workspace paths.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum JjComparison {
    /// Compares a revision (or revset) with its merged parent tree (`jj diff -r <rev>`).
    Revision(String),
    /// Compares two explicit revisions (`jj diff --from <from> --to <to>`).
    FromTo { from: String, to: String },
}

impl JjComparison {
    pub(crate) fn from_revisions(
        base: &str,
        base_explicit: bool,
        head: &str,
        head_explicit: bool,
    ) -> Result<Self> {
        match (base_explicit, head_explicit) {
            (false, false) => Ok(Self::Revision(DEFAULT_HEAD.to_string())),
            (false, true) => {
                validate_revision("head", head)?;
                Ok(Self::Revision(head.to_string()))
            }
            (true, false) => {
                validate_revision("base", base)?;
                if base == DEFAULT_BASE {
                    Ok(Self::Revision(DEFAULT_HEAD.to_string()))
                } else {
                    Ok(Self::FromTo {
                        from: base.to_string(),
                        to: DEFAULT_HEAD.to_string(),
                    })
                }
            }
            (true, true) => {
                validate_revision("base", base)?;
                validate_revision("head", head)?;
                if base == DEFAULT_BASE && head == DEFAULT_HEAD {
                    Ok(Self::Revision(DEFAULT_HEAD.to_string()))
                } else {
                    Ok(Self::FromTo {
                        from: base.to_string(),
                        to: head.to_string(),
                    })
                }
            }
        }
    }

    pub(crate) fn head(&self) -> &str {
        match self {
            Self::Revision(rev) => rev,
            Self::FromTo { to, .. } => to,
        }
    }

    pub(crate) fn compared(&self) -> String {
        match self {
            Self::Revision(rev) if rev == DEFAULT_HEAD => {
                format!("{DEFAULT_BASE}...{DEFAULT_HEAD}")
            }
            Self::Revision(rev) => format!("parents({rev})...{rev}"),
            Self::FromTo { from, to } => format!("{from}...{to}"),
        }
    }
}

/// Revision evidence recorded when changed paths were discovered from a Jujutsu workspace.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct JjChangeEvidence {
    pub(crate) root: PathBuf,
    pub(crate) comparison: JjComparison,
}

impl JjChangeEvidence {
    pub(crate) fn compared(&self) -> String {
        self.comparison.compared()
    }

    /// Reads the (before, after) contents of a changed workspace-relative file from Jujutsu.
    ///
    /// For a multi-parent merge revision, if every parent has identical content for `path`,
    /// that content is used as `before`; if parents disagree, `before` is `None` so lockfile
    /// attribution falls back conservatively instead of missing affected projects.
    pub(crate) fn file_versions(
        &self,
        workspace_root: &Path,
        path: &Path,
    ) -> Result<Vec<(Option<String>, Option<String>)>> {
        let repo_path = repo_relative_path(&self.root, workspace_root, path);
        match &self.comparison {
            JjComparison::FromTo { from, to } => {
                let before = file_at_revision(&self.root, from, &repo_path)?;
                let after = file_at_revision(&self.root, to, &repo_path)?;
                Ok(vec![(before, after)])
            }
            JjComparison::Revision(rev) => {
                let after = file_at_revision(&self.root, rev, &repo_path)?;
                let parents = parent_commit_ids(&self.root, rev)?;
                let before = match parents.as_slice() {
                    [] => None,
                    [parent] => file_at_revision(&self.root, parent, &repo_path)?,
                    [first, rest @ ..] => {
                        let first_content = file_at_revision(&self.root, first, &repo_path)?;
                        let mut all_match = true;
                        for parent in rest {
                            if file_at_revision(&self.root, parent, &repo_path)? != first_content {
                                all_match = false;
                                break;
                            }
                        }
                        if all_match { first_content } else { None }
                    }
                };
                Ok(vec![(before, after)])
            }
        }
    }
}

/// Returns the nearest ancestor Jujutsu workspace root for `dir`, or `None` when
/// `dir` is not inside a Jujutsu workspace or sits inside a closer Git repository.
pub(crate) fn find_workspace_root(dir: &Path) -> Option<PathBuf> {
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

/// Returns whether `revision` resolves to the same commit as the working-copy commit `@`.
pub(crate) fn is_working_copy_commit(jj_root: &Path, revision: &str) -> Result<bool> {
    validate_revision("head", revision)?;
    if revision == DEFAULT_HEAD {
        return Ok(true);
    }
    let head = resolve_single_commit(jj_root, revision)?;
    let working_copy = resolve_single_commit(jj_root, DEFAULT_HEAD)?;
    Ok(head == working_copy)
}

/// Collects paths relative to `workspace_root` changed according to `comparison`.
///
/// Runs without `--ignore-working-copy` so Jujutsu snapshots working-copy edits on the
/// first query. Paths outside `workspace_root` are excluded.
pub(crate) fn changed_paths(
    jj_root: &Path,
    workspace_root: &Path,
    comparison: &JjComparison,
) -> Result<BTreeSet<PathBuf>> {
    let prefix = workspace_prefix(jj_root, workspace_root);
    let mut cmd = jj_command(jj_root);
    cmd.arg("diff");
    let context = match comparison {
        JjComparison::Revision(rev) => {
            cmd.arg(format!("--revisions={rev}"));
            format!("jj diff -r {rev}")
        }
        JjComparison::FromTo { from, to } => {
            cmd.arg(format!("--from={from}"));
            cmd.arg(format!("--to={to}"));
            format!("jj diff --from {from} --to {to}")
        }
    };
    cmd.arg("--template").arg(DIFF_PATHS_TEMPLATE);
    if !prefix.as_os_str().is_empty() {
        cmd.arg(fileset_root_dir(&prefix)?);
    }

    let stdout = run_jj(cmd, &context)?;
    parse_json_paths(&stdout, &prefix)
}

/// Reads a UTF-8 file at a Jujutsu revision, returning `None` when the path does not exist there.
fn file_at_revision(jj_root: &Path, revision: &str, repo_path: &Path) -> Result<Option<String>> {
    validate_revision("revision", revision)?;
    let fileset = fileset_root_file(repo_path)?;
    let mut cmd = jj_command(jj_root);
    cmd.args(["file", "show"])
        .arg(format!("--revision={revision}"))
        .arg(&fileset);
    let output = cmd.output().wrap_err_with(|| {
        format!("failed to run jj file show for {repo_path:?} at {revision:?}")
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("No such path") {
            return Ok(None);
        }
        let detail = stderr.trim();
        return Err(eyre!(
            "jj file show for {repo_path:?} at {revision:?} failed: {detail}"
        ));
    }
    Ok(Some(String::from_utf8(output.stdout).wrap_err_with(
        || format!("Jujutsu file {repo_path:?} at {revision:?} is not UTF-8"),
    )?))
}

fn parent_commit_ids(jj_root: &Path, revision: &str) -> Result<Vec<String>> {
    validate_revision("revision", revision)?;
    let revset = format!("parents(({revision}))");
    let mut cmd = jj_command(jj_root);
    cmd.args(["log", "--no-graph"])
        .arg(format!("--revisions={revset}"))
        .arg("--template")
        .arg(COMMIT_ID_TEMPLATE);
    let stdout = run_jj(cmd, &format!("jj log -r {revset}"))?;
    parse_json_lines(&stdout, "jj log")
}

fn resolve_single_commit(jj_root: &Path, revision: &str) -> Result<String> {
    validate_revision("revision", revision)?;
    let mut cmd = jj_command(jj_root);
    cmd.args(["log", "--no-graph"])
        .arg(format!("--revisions={revision}"))
        .arg("--template")
        .arg(COMMIT_ID_TEMPLATE);
    let stdout = run_jj(cmd, &format!("jj log -r {revision}"))?;
    let commits = parse_json_lines(&stdout, "jj log")?;
    match commits.as_slice() {
        [commit] => Ok(commit.clone()),
        [] => Err(eyre!(
            "Jujutsu revision {revision:?} did not resolve to any commit"
        )),
        _ => Err(eyre!(
            "Jujutsu revision {revision:?} resolved to more than one commit"
        )),
    }
}

fn jj_command(jj_root: &Path) -> Command {
    let mut cmd = Command::new("jj");
    cmd.current_dir(jj_root).arg("-R").arg(jj_root).args([
        "--no-pager",
        "--color=never",
        "--quiet",
    ]);
    cmd
}

fn run_jj(mut cmd: Command, context: &str) -> Result<Vec<u8>> {
    let output = cmd
        .output()
        .wrap_err_with(|| format!("failed to run {context}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let detail = if !stderr.is_empty() { stderr } else { stdout };
        if detail.is_empty() {
            return Err(eyre!("{context} failed with status {}", output.status));
        }
        return Err(eyre!("{context} failed: {detail}"));
    }
    Ok(output.stdout)
}

fn validate_revision(name: &str, revision: &str) -> Result<()> {
    if revision.is_empty() || revision.contains('\0') {
        return Err(eyre!("invalid Jujutsu {name} revision {revision:?}"));
    }
    Ok(())
}

fn workspace_prefix(jj_root: &Path, workspace_root: &Path) -> PathBuf {
    let root = dunce::canonicalize(jj_root).unwrap_or_else(|_| jj_root.to_path_buf());
    let workspace =
        dunce::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    workspace
        .strip_prefix(&root)
        .map(Path::to_path_buf)
        .unwrap_or_default()
}

fn repo_relative_path(jj_root: &Path, workspace_root: &Path, path: &Path) -> PathBuf {
    let prefix = workspace_prefix(jj_root, workspace_root);
    if prefix.as_os_str().is_empty() {
        path.to_path_buf()
    } else {
        prefix.join(path)
    }
}

fn repo_relative_slash_path(path: &Path) -> Result<String> {
    let mut parts = Vec::new();
    for component in path.components() {
        let part = component
            .as_os_str()
            .to_str()
            .ok_or_else(|| eyre!("Jujutsu path {path:?} is not valid UTF-8"))?;
        parts.push(part);
    }
    Ok(parts.join("/"))
}

fn fileset_root_dir(path: &Path) -> Result<String> {
    let quoted = serde_json::to_string(&repo_relative_slash_path(path)?)?;
    Ok(format!("root:{quoted}"))
}

fn fileset_root_file(path: &Path) -> Result<String> {
    let quoted = serde_json::to_string(&repo_relative_slash_path(path)?)?;
    Ok(format!("root-file:{quoted}"))
}

fn parse_json_lines(stdout: &[u8], context: &str) -> Result<Vec<String>> {
    let stdout = std::str::from_utf8(stdout)
        .wrap_err_with(|| format!("{context} returned non-UTF-8 output"))?;
    let mut items = Vec::new();
    for line in stdout.lines() {
        if line.is_empty() {
            continue;
        }
        let value: String = serde_json::from_str(line)
            .wrap_err_with(|| format!("failed to parse {context} output line {line:?}"))?;
        items.push(value);
    }
    Ok(items)
}

fn parse_json_paths(stdout: &[u8], prefix: &Path) -> Result<BTreeSet<PathBuf>> {
    let entries = parse_json_lines(stdout, "jj diff")?;
    let mut paths = BTreeSet::new();
    for raw in entries {
        let path = PathBuf::from(raw);
        let relative = if prefix.as_os_str().is_empty() {
            path
        } else {
            let Ok(stripped) = path.strip_prefix(prefix) else {
                continue;
            };
            stripped.to_path_buf()
        };
        if !relative.as_os_str().is_empty() {
            paths.insert(relative);
        }
    }
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn jj_run(dir: &Path, args: &[&str]) -> String {
        let output = Command::new("jj")
            .current_dir(dir)
            .env("JJ_USER", "Test")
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

    fn init_non_colocated_jj() -> tempfile::TempDir {
        let temp = tempfile::tempdir().unwrap();
        jj_run(temp.path(), &["git", "init", "--no-colocate", "."]);
        assert!(!temp.path().join(".git").exists());
        temp
    }

    fn current_commit(dir: &Path) -> String {
        jj_run(dir, &["log", "-r", "@", "--no-graph", "-T", "commit_id"])
            .trim()
            .to_string()
    }

    fn paths(names: &[&str]) -> BTreeSet<PathBuf> {
        names.iter().map(PathBuf::from).collect()
    }

    #[test]
    fn find_workspace_root_prefers_nearest_vcs_boundary() {
        let temp = tempfile::tempdir().unwrap();
        let root = dunce::canonicalize(temp.path()).unwrap();

        // Plain directory: neither Git nor JJ.
        assert_eq!(find_workspace_root(&root), None);

        // Non-colocated JJ workspace and nested subdir.
        let jj_ws = root.join("jj_ws");
        std::fs::create_dir_all(jj_ws.join(".jj")).unwrap();
        std::fs::create_dir_all(jj_ws.join("sub/deep")).unwrap();
        assert_eq!(find_workspace_root(&jj_ws), Some(jj_ws.clone()));
        assert_eq!(
            find_workspace_root(&jj_ws.join("sub/deep")),
            Some(jj_ws.clone())
        );

        // Git repo nested inside a JJ workspace stays Git.
        let nested_git = jj_ws.join("vendor/git_dep");
        std::fs::create_dir_all(nested_git.join(".git")).unwrap();
        assert_eq!(find_workspace_root(&nested_git), None);

        // Colocated JJ workspace (.jj + .git at same root) uses JJ.
        let colocated = root.join("colocated");
        std::fs::create_dir_all(colocated.join(".jj")).unwrap();
        std::fs::create_dir_all(colocated.join(".git")).unwrap();
        assert_eq!(find_workspace_root(&colocated), Some(colocated));

        // JJ workspace nested inside a Git repo uses JJ.
        let git_ws = root.join("git_ws");
        std::fs::create_dir_all(git_ws.join(".git")).unwrap();
        let nested_jj = git_ws.join("sub/jj_child");
        std::fs::create_dir_all(nested_jj.join(".jj")).unwrap();
        assert_eq!(find_workspace_root(&git_ws), None);
        assert_eq!(find_workspace_root(&nested_jj), Some(nested_jj));
    }

    #[test]
    fn merge_default_snapshots_live_edits_and_supports_explicit_and_bad_revisions() {
        let temp = init_non_colocated_jj();
        let root = temp.path();

        std::fs::create_dir_all(root.join("lib")).unwrap();
        std::fs::create_dir_all(root.join("app")).unwrap();
        std::fs::create_dir_all(root.join("other")).unwrap();
        std::fs::write(root.join("lib/input"), "base\n").unwrap();
        let base = current_commit(root);

        jj_run(root, &["new", &base]);
        std::fs::write(root.join("app/left"), "left\n").unwrap();
        let left = current_commit(root);

        jj_run(root, &["new", &base]);
        std::fs::write(root.join("other/right"), "right\n").unwrap();
        let right = current_commit(root);

        jj_run(root, &["new", &left, &right]);

        let jj_root = find_workspace_root(root).unwrap();
        let default = JjComparison::Revision(DEFAULT_HEAD.to_string());

        // Clean merge has no changes relative to the merged parent tree.
        assert_eq!(changed_paths(&jj_root, root, &default).unwrap(), paths(&[]));

        // Edit without running any JJ command first: first query must snapshot.
        std::fs::write(root.join("lib/input"), "changed\n").unwrap();
        assert_eq!(
            changed_paths(&jj_root, root, &default).unwrap(),
            paths(&["lib/input"])
        );

        // Explicit historical range selects only that range's changes.
        let history = JjComparison::FromTo {
            from: base,
            to: right,
        };
        assert_eq!(
            changed_paths(&jj_root, root, &history).unwrap(),
            paths(&["other/right"])
        );

        // Equal valid revisions return an empty set.
        let equal = JjComparison::FromTo {
            from: left.clone(),
            to: left,
        };
        assert_eq!(changed_paths(&jj_root, root, &equal).unwrap(), paths(&[]));

        // Bad revision must fail with the bad revision name in the error.
        let bad = JjComparison::FromTo {
            from: "missing_base".to_string(),
            to: "@".to_string(),
        };
        let err = changed_paths(&jj_root, root, &bad).unwrap_err();
        assert!(
            err.to_string().contains("missing_base"),
            "unexpected error: {err:#}"
        );

        // Equal bad revisions must still fail rather than short-circuiting.
        let bad_equal = JjComparison::FromTo {
            from: "missing_both".to_string(),
            to: "missing_both".to_string(),
        };
        let err = changed_paths(&jj_root, root, &bad_equal).unwrap_err();
        assert!(
            err.to_string().contains("missing_both"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn changed_paths_handle_spaces_deletions_renames_and_subdirectories() {
        let temp = init_non_colocated_jj();
        let root = temp.path();

        std::fs::create_dir_all(root.join("nested")).unwrap();
        std::fs::write(root.join("old name.txt"), "old\n").unwrap();
        std::fs::write(root.join("nested/delete me.txt"), "gone\n").unwrap();
        std::fs::write(root.join("nested/keep.txt"), "before\n").unwrap();
        let base = current_commit(root);

        jj_run(root, &["new", &base]);
        std::fs::rename(root.join("old name.txt"), root.join("new name.txt")).unwrap();
        std::fs::remove_file(root.join("nested/delete me.txt")).unwrap();
        std::fs::write(root.join("nested/keep.txt"), "after\n").unwrap();
        std::fs::write(root.join("nested/space name.txt"), "added\n").unwrap();

        let jj_root = find_workspace_root(root).unwrap();
        let default = JjComparison::Revision(DEFAULT_HEAD.to_string());

        assert_eq!(
            changed_paths(&jj_root, root, &default).unwrap(),
            paths(&[
                "nested/delete me.txt",
                "nested/keep.txt",
                "nested/space name.txt",
                "new name.txt",
                "old name.txt",
            ])
        );
        assert_eq!(
            changed_paths(&jj_root, &root.join("nested"), &default).unwrap(),
            paths(&["delete me.txt", "keep.txt", "space name.txt"])
        );
    }

    #[test]
    fn file_versions_reads_single_parent_explicit_range_and_merge_lockfiles() {
        let temp = init_non_colocated_jj();
        let root = temp.path();

        std::fs::write(root.join("Cargo.lock"), "v0\n").unwrap();
        let base = current_commit(root);

        jj_run(root, &["new", &base]);
        std::fs::write(root.join("left.txt"), "l\n").unwrap();
        let left = current_commit(root);

        jj_run(root, &["new", &base]);
        std::fs::write(root.join("right.txt"), "r\n").unwrap();
        let right = current_commit(root);

        // Merge where both parents agree on Cargo.lock, and @ edits it.
        jj_run(root, &["new", &left, &right]);
        std::fs::write(root.join("Cargo.lock"), "v1\n").unwrap();
        let jj_root = find_workspace_root(root).unwrap();
        let default_evidence = JjChangeEvidence {
            root: jj_root.clone(),
            comparison: JjComparison::Revision(DEFAULT_HEAD.to_string()),
        };
        assert_eq!(
            changed_paths(&jj_root, root, &default_evidence.comparison).unwrap(),
            paths(&["Cargo.lock"])
        );
        assert_eq!(
            default_evidence
                .file_versions(root, Path::new("Cargo.lock"))
                .unwrap(),
            vec![(Some("v0\n".to_string()), Some("v1\n".to_string()))]
        );

        // Explicit range reading an added file (missing at base, present at left).
        let range_evidence = JjChangeEvidence {
            root: jj_root,
            comparison: JjComparison::FromTo {
                from: base,
                to: left,
            },
        };
        assert_eq!(
            range_evidence
                .file_versions(root, Path::new("left.txt"))
                .unwrap(),
            vec![(None, Some("l\n".to_string()))]
        );
    }
}
