//! Safe, resolved structural metadata of the actual dispatched [`Task`].
//!
//! Exposed as `task` in a task's own environment templates and reusable by
//! downstream integrations (such as typed task runtimes) without re-querying
//! the CLI or leaking process environment, task env/vars, secret declarations
//! or values, dependency arguments/env, executable command bodies, or transient
//! cache/change evidence.

use super::Task;
use crate::config::Config;
use crate::config::env_directive::{EnvDirective, Rendered};
use crate::tera::{contains_template_syntax, raw_block_end, template_tag_end};
use eyre::Result;
use mise_config::task::{Silent, TaskDaemons, TaskDep, TaskOutputs};
use serde::Serialize;
use serde::ser::SerializeMap;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A dependency selector retained in [`TaskContext`] with private arguments
/// and environment overrides stripped.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TaskDepSelector {
    pub task: String,
    pub tags: Vec<String>,
    pub optional: bool,
}

impl TaskDepSelector {
    /// Project a resolved [`TaskDep`] down to its selector only, stripping any
    /// private dependency `args` and `env`.
    pub fn from_dep(dep: &TaskDep) -> Self {
        let mut task = dep.task.clone();
        if dep.args.is_empty()
            && dep.env.is_empty()
            && !task.is_empty()
            && !contains_template_syntax(&task)
        {
            let mut parsed = dep.clone();
            if parsed.parse_shell_style_env().is_ok() {
                task = parsed.task;
            }
        }
        Self {
            task,
            tags: dep.tags.clone(),
            optional: dep.optional,
        }
    }
}

impl From<&TaskDep> for TaskDepSelector {
    fn from(dep: &TaskDep) -> Self {
        Self::from_dep(dep)
    }
}

impl Serialize for TaskDepSelector {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        if self.optional || !self.tags.is_empty() {
            let mut map = serializer.serialize_map(None)?;
            if !self.task.is_empty() || self.tags.is_empty() {
                map.serialize_entry("task", &self.task)?;
            }
            if !self.tags.is_empty() {
                map.serialize_entry("tag", &self.tags)?;
            }
            if self.optional {
                map.serialize_entry("optional", &true)?;
            }
            map.end()
        } else {
            serializer.serialize_str(&self.task)
        }
    }
}

/// Safe, resolved structural metadata of the actual dispatched [`Task`].
///
/// Explicitly empty collection and string fields remain present so consumers
/// can distinguish an empty declaration from an omitted/redacted field.
/// Sensitive or executable fields (`env`, `vars`, `secrets`, `run`,
/// `run_windows`, `skip_if`, `tools`, `cache`) and transient runtime state
/// (history, cache/change evidence) are intentionally excluded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TaskContext {
    pub name: String,
    pub aliases: Vec<String>,
    pub tags: Vec<String>,
    pub description: String,
    pub source: String,
    pub config_sources: Vec<String>,
    pub depends: Vec<TaskDepSelector>,
    pub depends_post: Vec<TaskDepSelector>,
    pub wait_for: Vec<TaskDepSelector>,
    pub daemons: Option<TaskDaemons>,
    pub dir: Option<String>,
    pub hide: bool,
    pub raw: bool,
    pub interactive: bool,
    pub quiet: bool,
    pub silent: Silent,
    pub sources: Vec<String>,
    pub outputs: TaskOutputs,
    pub file: Option<String>,
}

impl TaskContext {
    /// Build the safe resolved structural metadata for `task`, resolving its
    /// working directory against `config` (matching `mise tasks info --json`).
    pub async fn from_task(task: &Task, config: &Arc<Config>) -> Result<Self> {
        let dir = task.dir(config).await?;
        Ok(Self::from_task_with_dir(task, dir))
    }

    /// Build the safe resolved structural metadata for `task` using an
    /// already-resolved directory. Performs no I/O, template rendering, or
    /// subprocess execution.
    pub fn from_task_with_dir(task: &Task, dir: Option<PathBuf>) -> Self {
        Self {
            name: task.shown_name().to_string(),
            aliases: task.aliases.clone(),
            tags: task.tags.clone(),
            description: task.description.clone(),
            source: task.config_source.to_string_lossy().into_owned(),
            config_sources: task
                .config_sources()
                .into_iter()
                .map(|source| source.to_string_lossy().into_owned())
                .collect(),
            depends: task.depends.iter().map(TaskDepSelector::from_dep).collect(),
            depends_post: task
                .depends_post
                .iter()
                .map(TaskDepSelector::from_dep)
                .collect(),
            wait_for: task
                .wait_for
                .iter()
                .map(TaskDepSelector::from_dep)
                .collect(),
            daemons: task.daemons.clone(),
            dir: dir.map(|p| p.to_string_lossy().into_owned()),
            hide: task.hide,
            raw: task.raw,
            interactive: task.interactive,
            quiet: task.quiet,
            silent: task.silent.clone(),
            sources: task.sources.clone(),
            outputs: task.outputs.clone(),
            file: task.file.as_ref().map(|p| p.to_string_lossy().into_owned()),
        }
    }

    /// Compute a stable BLAKE3 fingerprint of the consumed portion of this
    /// structural metadata, or `None` when `usage` is [`TaskContextUsage::None`].
    pub fn fingerprint(&self, usage: &TaskContextUsage) -> Option<String> {
        match usage {
            TaskContextUsage::None => None,
            TaskContextUsage::All => {
                let value = serde_json::to_value(self).ok()?;
                let mut hasher = blake3::Hasher::new();
                hasher.update(b"v1\0all\0");
                update_canonical_json(&mut hasher, &value);
                Some(hasher.finalize().to_hex().to_string())
            }
            TaskContextUsage::Fields(fields) => {
                let value = serde_json::to_value(self).ok()?;
                let obj = value.as_object()?;
                let mut hasher = blake3::Hasher::new();
                hasher.update(b"v1\0fields\0");
                for field in fields {
                    hasher.update(&(field.len() as u64).to_le_bytes());
                    hasher.update(field.as_bytes());
                    match obj.get(field) {
                        Some(field_value) => {
                            hasher.update(b"\x01");
                            update_canonical_json(&mut hasher, field_value);
                        }
                        None => {
                            hasher.update(b"\x00");
                        }
                    }
                }
                Some(hasher.finalize().to_hex().to_string())
            }
        }
    }
}

/// How a task's own environment templates consume the `task` context binding.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum TaskContextUsage {
    /// No environment template references `task`.
    #[default]
    None,
    /// Only static top-level fields of `task` are accessed (for example
    /// `{{ task.description }}` or `{{ task["tags"] }}`).
    Fields(BTreeSet<String>),
    /// The `task` object is consumed as a whole (for example
    /// `{{ task | json_encode }}`, `{% set t = task %}`, `task is defined`,
    /// or dynamic indexing `task[key]`).
    All,
}

impl TaskContextUsage {
    pub fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    pub fn needs_dir(&self) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Fields(fields) => fields.contains("dir"),
        }
    }

    fn add_field(&mut self, field: &str) {
        match self {
            Self::None => {
                let mut fields = BTreeSet::new();
                fields.insert(field.to_string());
                *self = Self::Fields(fields);
            }
            Self::Fields(fields) => {
                fields.insert(field.to_string());
            }
            Self::All => {}
        }
    }

    fn mark_all(&mut self) {
        *self = Self::All;
    }
}

impl Task {
    /// Build the safe resolved structural metadata of this dispatched task.
    pub async fn task_context(&self, config: &Arc<Config>) -> Result<TaskContext> {
        TaskContext::from_task(self, config).await
    }

    /// Build the safe resolved structural metadata of this dispatched task
    /// using an already-resolved directory.
    pub fn task_context_with_dir(&self, dir: Option<PathBuf>) -> TaskContext {
        TaskContext::from_task_with_dir(self, dir)
    }

    /// Determine whether and how this task's own environment templates consume
    /// the `task` context binding.
    ///
    /// Already-rendered values passed from parent/dependency invocations
    /// (`Rendered::Templates` / `Rendered::Final`) are not evaluated as Tera
    /// templates and are excluded.
    pub fn env_task_context_usage(&self) -> TaskContextUsage {
        let mut usage = TaskContextUsage::None;
        for (directive, _) in self.render_env_directives() {
            match directive {
                EnvDirective::Val(_, v, opts) if opts.rendered == Rendered::No => {
                    scan_template_for_task_usage(&v, &mut usage);
                }
                EnvDirective::Default(_, v, _)
                | EnvDirective::File(v, _)
                | EnvDirective::Path(v, _)
                | EnvDirective::Source(v, _)
                | EnvDirective::PythonVenv { path: v, .. } => {
                    scan_template_for_task_usage(&v, &mut usage);
                }
                EnvDirective::FileGroup(paths, _) => {
                    for p in paths {
                        scan_template_for_task_usage(&p, &mut usage);
                        if usage == TaskContextUsage::All {
                            return usage;
                        }
                    }
                }
                _ => {}
            }
            if usage == TaskContextUsage::All {
                return usage;
            }
        }
        usage
    }

    /// Determine whether and how this task consumes its resolved [`TaskContext`],
    /// either through its own environment templates or directly as a Nusage
    /// (`nus`) handler.
    pub(crate) async fn task_context_usage(
        &self,
        config: &Arc<Config>,
        task_file: Option<&Path>,
        run_shell: Option<&str>,
    ) -> Result<TaskContextUsage> {
        let usage = self.env_task_context_usage();
        if usage == TaskContextUsage::All {
            return Ok(usage);
        }
        if crate::task::task_executor::task_runs_nusage(self, config, task_file, run_shell).await? {
            return Ok(TaskContextUsage::All);
        }
        Ok(usage)
    }

    /// Compute a structural metadata fingerprint for source freshness when this
    /// task consumes [`TaskContext`] (via its own environment templates or as a
    /// Nusage handler), or `None` otherwise.
    pub(crate) async fn task_context_fingerprint(
        &self,
        config: &Arc<Config>,
        task_file: Option<&Path>,
        run_shell: Option<&str>,
    ) -> Result<Option<String>> {
        let usage = self
            .task_context_usage(config, task_file, run_shell)
            .await?;
        self.task_context_fingerprint_for_usage(config, &usage)
            .await
    }

    /// Compute a structural metadata fingerprint for an actual Nusage handler's
    /// artifact cache key, or `None` for unrelated tasks.
    pub(crate) async fn nusage_task_context_fingerprint(
        &self,
        config: &Arc<Config>,
        task_file: Option<&Path>,
        run_shell: Option<&str>,
    ) -> Result<Option<String>> {
        if !crate::task::task_executor::task_runs_nusage(self, config, task_file, run_shell).await?
        {
            return Ok(None);
        }
        self.task_context_fingerprint_for_usage(config, &TaskContextUsage::All)
            .await
    }

    async fn task_context_fingerprint_for_usage(
        &self,
        config: &Arc<Config>,
        usage: &TaskContextUsage,
    ) -> Result<Option<String>> {
        if usage.is_none() {
            return Ok(None);
        }
        let dir = if usage.needs_dir() {
            self.dir(config).await?
        } else {
            None
        };
        let ctx = self.task_context_with_dir(dir);
        Ok(ctx.fingerprint(usage))
    }
}

fn scan_template_for_task_usage(input: &str, usage: &mut TaskContextUsage) {
    if !contains_template_syntax(input) || *usage == TaskContextUsage::All {
        return;
    }
    let bytes = input.as_bytes();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'{' && matches!(bytes[i + 1], b'{' | b'%' | b'#') {
            if bytes[i + 1] == b'%'
                && let Some(raw_end) = raw_block_end(&input[i..])
            {
                i += raw_end;
                continue;
            }
            let close = match bytes[i + 1] {
                b'{' => "}}",
                b'%' => "%}",
                _ => "#}",
            };
            let end = template_tag_end(&input[i..], close).map_or(input.len(), |e| i + e);
            if bytes[i + 1] != b'#' {
                let mut inner_start = i + 2;
                if bytes.get(inner_start) == Some(&b'-') {
                    inner_start += 1;
                }
                let mut inner_end = end.saturating_sub(2);
                if inner_end > inner_start && bytes.get(inner_end - 1) == Some(&b'-') {
                    inner_end -= 1;
                }
                if inner_start < inner_end {
                    scan_tag_for_task_usage(&input[inner_start..inner_end], usage);
                    if *usage == TaskContextUsage::All {
                        return;
                    }
                }
            }
            i = end;
        } else {
            i += 1;
        }
    }
}

fn scan_tag_for_task_usage(tag: &str, usage: &mut TaskContextUsage) {
    let bytes = tag.as_bytes();
    let is_ident_start = |b: u8| b.is_ascii_alphabetic() || b == b'_';
    let is_ident_cont = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' | b'\'' | b'`' => {
                let quote = bytes[i];
                i += 1;
                while i < bytes.len() {
                    if quote != b'`' && bytes[i] == b'\\' {
                        i = (i + 2).min(bytes.len());
                        continue;
                    }
                    if bytes[i] == quote {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
            }
            b if is_ident_start(b) => {
                let start = i;
                i += 1;
                while i < bytes.len() && is_ident_cont(bytes[i]) {
                    i += 1;
                }
                if &bytes[start..i] != b"task" {
                    continue;
                }
                let before = trim_ascii_end(&bytes[..start]);
                // Attribute access (`env.task`, `vars.task`) is not the root `task` binding,
                // while spread syntax (`...task`) does read the root binding.
                if before.ends_with(b".") && !before.ends_with(b"...") {
                    continue;
                }
                let after = skip_ascii_ws(bytes, i);
                if let Some(&next) = bytes.get(after) {
                    // Key in a map literal (`{ task: ... }`) or keyword/assignment target
                    // (`fn(task=...)`, `{% set task = ... %}`), not a read of `task`.
                    if next == b':' || (next == b'=' && bytes.get(after + 1) != Some(&b'=')) {
                        continue;
                    }
                    if next == b'.' {
                        let field_start = skip_ascii_ws(bytes, after + 1);
                        if bytes.get(field_start).is_some_and(|&c| is_ident_start(c)) {
                            let mut field_end = field_start + 1;
                            while field_end < bytes.len() && is_ident_cont(bytes[field_end]) {
                                field_end += 1;
                            }
                            usage.add_field(&tag[field_start..field_end]);
                            continue;
                        }
                    } else if next == b'['
                        && let Some(field) = parse_static_bracket_field(tag, after + 1)
                    {
                        usage.add_field(field);
                        continue;
                    }
                }
                usage.mark_all();
                return;
            }
            _ => i += 1,
        }
    }
}

fn trim_ascii_end(mut bytes: &[u8]) -> &[u8] {
    while let Some((&last, rest)) = bytes.split_last() {
        if last.is_ascii_whitespace() {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

fn skip_ascii_ws(bytes: &[u8], mut idx: usize) -> usize {
    while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
        idx += 1;
    }
    idx
}

fn parse_static_bracket_field(tag: &str, after_open_bracket: usize) -> Option<&str> {
    let bytes = tag.as_bytes();
    let quote_idx = skip_ascii_ws(bytes, after_open_bracket);
    let quote = *bytes.get(quote_idx)?;
    if quote != b'"' && quote != b'\'' {
        return None;
    }
    let content_start = quote_idx + 1;
    let mut idx = content_start;
    while idx < bytes.len() {
        if bytes[idx] == b'\\' {
            return None;
        }
        if bytes[idx] == quote {
            let close_idx = skip_ascii_ws(bytes, idx + 1);
            if bytes.get(close_idx) == Some(&b']') {
                return Some(&tag[content_start..idx]);
            }
            return None;
        }
        idx += 1;
    }
    None
}

fn update_canonical_json(hasher: &mut blake3::Hasher, value: &serde_json::Value) {
    match value {
        serde_json::Value::Null => {
            hasher.update(b"n");
        }
        serde_json::Value::Bool(b) => {
            hasher.update(if *b { b"t" } else { b"f" });
        }
        serde_json::Value::Number(n) => {
            hasher.update(b"i");
            let s = n.to_string();
            hasher.update(&(s.len() as u64).to_le_bytes());
            hasher.update(s.as_bytes());
        }
        serde_json::Value::String(s) => {
            hasher.update(b"s");
            hasher.update(&(s.len() as u64).to_le_bytes());
            hasher.update(s.as_bytes());
        }
        serde_json::Value::Array(items) => {
            hasher.update(b"[");
            hasher.update(&(items.len() as u64).to_le_bytes());
            for item in items {
                update_canonical_json(hasher, item);
            }
            hasher.update(b"]");
        }
        serde_json::Value::Object(map) => {
            hasher.update(b"{");
            let sorted: BTreeMap<&str, &serde_json::Value> =
                map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            hasher.update(&(sorted.len() as u64).to_le_bytes());
            for (k, v) in sorted {
                hasher.update(&(k.len() as u64).to_le_bytes());
                hasher.update(k.as_bytes());
                update_canonical_json(hasher, v);
            }
            hasher.update(b"}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::config_file::mise_toml::EnvList;
    use crate::task::RunEntry;
    use indexmap::IndexMap;
    use pretty_assertions::assert_eq;

    fn val(key: &str, value: &str) -> EnvDirective {
        EnvDirective::Val(key.into(), value.into(), Default::default())
    }

    #[test]
    fn dep_selector_retains_selector_and_strips_private_args_and_env() {
        let dep = TaskDep {
            task: "prepare".into(),
            args: vec!["dep-arg-sentinel".into()],
            env: IndexMap::from([("DEP_PRIVATE".into(), "dep-env-sentinel".into())]),
            optional: false,
            tags: vec![],
        };
        let selector = TaskDepSelector::from_dep(&dep);
        assert_eq!(
            serde_json::to_value(&selector).unwrap(),
            serde_json::json!("prepare")
        );

        let optional_tag_dep = TaskDep {
            task: "a:*".into(),
            args: vec!["secret-arg".into()],
            env: IndexMap::from([("TOKEN".into(), "secret-val".into())]),
            optional: true,
            tags: vec!["lint".into()],
        };
        let selector = TaskDepSelector::from_dep(&optional_tag_dep);
        assert_eq!(
            serde_json::to_value(&selector).unwrap(),
            serde_json::json!({ "task": "a:*", "tag": ["lint"], "optional": true })
        );

        let tag_only = TaskDep {
            task: String::new(),
            args: vec!["secret-arg".into()],
            env: IndexMap::from([("TOKEN".into(), "secret-val".into())]),
            optional: false,
            tags: vec!["check".into()],
        };
        let selector = TaskDepSelector::from_dep(&tag_only);
        assert_eq!(
            serde_json::to_value(&selector).unwrap(),
            serde_json::json!({ "tag": ["check"] })
        );

        let shell_style: TaskDep = "DEP_PRIVATE=secret prepare dep-arg-sentinel"
            .parse()
            .unwrap();
        let selector = TaskDepSelector::from_dep(&shell_style);
        assert_eq!(
            serde_json::to_value(&selector).unwrap(),
            serde_json::json!("prepare")
        );
    }

    #[test]
    fn task_context_omits_sensitive_and_executable_fields_and_preserves_empty() {
        let task = Task {
            name: "//east:report".into(),
            display_name: "//east:report".into(),
            description: "Render one".into(),
            tags: vec!["report".into()],
            config_source: PathBuf::from("/repo/east/mise.toml"),
            additional_config_sources: vec![PathBuf::from("/repo/mise.toml")],
            depends: vec![TaskDep {
                task: "prepare".into(),
                args: vec!["dep-arg-sentinel".into()],
                env: IndexMap::from([("DEP_PRIVATE".into(), "dep-env-sentinel".into())]),
                optional: false,
                tags: vec![],
            }],
            sources: vec!["input".into()],
            outputs: TaskOutputs::Files(vec!["report.json".into()]),
            env: EnvList(vec![val("PRIVATE", "private-marker")]),
            run: vec![RunEntry::Script("echo secret-command-body".into())],
            skip_if: Some("test -f skip-body".into()),
            secrets: Some(
                serde_json::from_str::<mise_config::task::TaskSecrets>(r#"["REPORT_SECRET"]"#)
                    .unwrap(),
            ),
            ..Default::default()
        };

        let ctx = task.task_context_with_dir(Some(PathBuf::from("/repo/east")));
        let value = serde_json::to_value(&ctx).unwrap();
        let encoded = serde_json::to_string(&ctx).unwrap();

        assert_eq!(value["name"], "//east:report");
        assert_eq!(value["tags"], serde_json::json!(["report"]));
        assert_eq!(value["description"], "Render one");
        assert_eq!(value["depends"], serde_json::json!(["prepare"]));
        assert_eq!(value["sources"], serde_json::json!(["input"]));
        assert_eq!(value["outputs"], serde_json::json!(["report.json"]));
        assert_eq!(
            value["config_sources"],
            serde_json::json!(["/repo/east/mise.toml", "/repo/mise.toml"])
        );
        assert_eq!(value["dir"], "/repo/east");
        assert!(value.get("env").is_none());
        assert!(value.get("vars").is_none());
        assert!(value.get("run").is_none());
        assert!(value.get("secrets").is_none());
        assert!(value.get("skip_if").is_none());
        assert!(value.get("cache").is_none());
        assert!(value.get("tools").is_none());
        for forbidden in [
            "private-marker",
            "dep-arg-sentinel",
            "dep-env-sentinel",
            "REPORT_SECRET",
            "secret-command-body",
            "skip-body",
        ] {
            assert!(
                !encoded.contains(forbidden),
                "leaked {forbidden} in {encoded}"
            );
        }

        // Explicitly empty fields remain present while redacted fields stay omitted.
        let bare = Task {
            name: "bare".into(),
            display_name: "bare".into(),
            config_source: PathBuf::from("/repo/mise.toml"),
            outputs: TaskOutputs::NoFiles,
            env: EnvList(vec![val("PRIVATE", "private-marker")]),
            run: vec![RunEntry::Script("echo body".into())],
            ..Default::default()
        };
        let bare_value = serde_json::to_value(bare.task_context_with_dir(None)).unwrap();
        assert_eq!(bare_value["name"], "bare");
        assert_eq!(bare_value["tags"], serde_json::json!([]));
        assert_eq!(bare_value["description"], "");
        assert_eq!(bare_value["depends"], serde_json::json!([]));
        assert_eq!(bare_value["sources"], serde_json::json!([]));
        assert_eq!(bare_value["outputs"], serde_json::json!([]));
        assert!(bare_value.get("env").is_none());
        assert!(bare_value.get("run").is_none());
        assert!(bare_value.get("secrets").is_none());
    }

    #[test]
    fn env_task_context_usage_classifies_templates_accurately() {
        let usage_for = |directives: Vec<EnvDirective>| {
            let task = Task {
                env: EnvList(directives),
                ..Default::default()
            };
            task.env_task_context_usage()
        };

        assert_eq!(
            usage_for(vec![val("A", "plain task text")]),
            TaskContextUsage::None
        );
        assert_eq!(
            usage_for(vec![val("A", "{{ env.task }}")]),
            TaskContextUsage::None
        );
        assert_eq!(
            usage_for(vec![val("A", "{{ vars.task }}")]),
            TaskContextUsage::None
        );
        assert_eq!(
            usage_for(vec![val("A", "{{ my_task.name }}")]),
            TaskContextUsage::None
        );
        assert_eq!(
            usage_for(vec![val("A", "{# task.description #}")]),
            TaskContextUsage::None
        );
        assert_eq!(
            usage_for(vec![val(
                "A",
                "{% raw %}{{ task | json_encode }}{% endraw %}"
            )]),
            TaskContextUsage::None
        );
        assert_eq!(
            usage_for(vec![val("A", r#"{{ "task" }}"#)]),
            TaskContextUsage::None
        );
        assert_eq!(
            usage_for(vec![EnvDirective::rendered(
                "A".into(),
                "{{ task | json_encode }}".into(),
                Rendered::Final
            )]),
            TaskContextUsage::None
        );
        assert_eq!(
            usage_for(vec![EnvDirective::rendered(
                "A".into(),
                "{{ task.description }}".into(),
                Rendered::Templates
            )]),
            TaskContextUsage::None
        );

        assert_eq!(
            usage_for(vec![val("A", "{{ task.description }}")]),
            TaskContextUsage::Fields(BTreeSet::from(["description".to_string()]))
        );
        assert_eq!(
            usage_for(vec![
                val("A", "{{ task.name }}"),
                val("B", r#"{{ task["tags"] | join(sep=",") }}"#),
            ]),
            TaskContextUsage::Fields(BTreeSet::from(["name".to_string(), "tags".to_string()]))
        );
        assert_eq!(
            usage_for(vec![val(
                "SNAPSHOT",
                "{% if task is defined %}{{ task | json_encode }}{% else %}null{% endif %}"
            )]),
            TaskContextUsage::All
        );
        assert_eq!(
            usage_for(vec![val("A", "{{ task[dynamic_key] }}")]),
            TaskContextUsage::All
        );
        assert_eq!(
            usage_for(vec![val("A", "{{ {...task} | json_encode }}")]),
            TaskContextUsage::All
        );
    }

    #[test]
    fn fingerprint_tracks_only_consumed_structural_metadata() {
        let mut task = Task {
            name: "//east:report".into(),
            display_name: "//east:report".into(),
            description: "Render one".into(),
            tags: vec!["report".into()],
            ..Default::default()
        };
        let ctx_one = task.task_context_with_dir(None);
        task.description = "Render two".into();
        let ctx_two = task.task_context_with_dir(None);

        assert_eq!(ctx_one.fingerprint(&TaskContextUsage::None), None);

        // Consuming whole task or description reflects the description change.
        assert_ne!(
            ctx_one.fingerprint(&TaskContextUsage::All),
            ctx_two.fingerprint(&TaskContextUsage::All)
        );
        let desc_only = TaskContextUsage::Fields(BTreeSet::from(["description".to_string()]));
        assert_ne!(
            ctx_one.fingerprint(&desc_only),
            ctx_two.fingerprint(&desc_only)
        );

        // Consuming only name ignores an unconsumed description change.
        let name_only = TaskContextUsage::Fields(BTreeSet::from(["name".to_string()]));
        assert_eq!(
            ctx_one.fingerprint(&name_only),
            ctx_two.fingerprint(&name_only)
        );
    }
}
