use crate::cmd::CmdLineRunner;
use crate::config::{Config, Settings, SettingsExt};
use crate::duration;
use crate::file::display_path;
use crate::sandbox::SandboxConfig;
use crate::task::TaskArtifactCache;
use crate::task::task_cache::CommandInput;
use crate::task::task_cache_sandbox::{self, SandboxUse};
use crate::task::task_changes::TaskChanges;
use crate::task::task_lock;
use crate::task::task_output::{TaskOutput, trunc};
use crate::task::task_script_parser::{EnvWords, resolve_env};
use crate::task::task_source_checker::{remove_auto_output, task_cwd};
use crate::task::{Task, TaskCacheAudit, TaskCacheOutput, TaskContext};
use crate::ui::style;
use duct::IntoExecutablePath;
use eyre::{Context, Report, Result, bail};
use itertools::Itertools;
#[cfg(unix)]
use nix::errno::Errno;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::io::IsTerminal;
use std::ops::Deref;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, SystemTime};
use xx::file;

use super::shard::keep_own_shard_env;
#[cfg(windows)]
use super::shell::{cmd_shell_cannot_use_dir, unc_working_dir_error};
use super::shell::{display_first_command, file_task_shell, ps1_shim, runs_without_a_shell};
use super::{RuntimeLockGuard, TaskExecContext, TaskExecutor, acquire_runtime_lock};
use crate::secrets::SpawnSecrets;

const COMMAND_INPUT_TIMEOUT: Duration = Duration::from_secs(30);
const COMMAND_INPUT_MAX_OUTPUT_BYTES: usize = 16 * 1024 * 1024;
const NUS_MISE_ENV: &str = "NUS_MISE";
const NUS_MISE_VARS_ENV: &str = "NUS_MISE_VARS";

/// Native `MISE_TASK_*` variables that Nusage's `mise_host::project` maps onto
/// `$mise.task.<field>` and rejects as duplicates if also present in `NUS_MISE.task`.
const NUSAGE_NATIVE_TASK_ENV_FIELDS: &[(&str, &str)] = &[
    ("MISE_TASK_NAME", "name"),
    ("MISE_TASK_FILE", "file"),
    ("MISE_TASK_DIR", "dir"),
    ("MISE_TASK_COLOR", "color"),
    ("MISE_TASK_TIMINGS", "timings"),
    ("MISE_TASK_MATRIX", "matrix"),
    ("MISE_TASK_LOCKS", "locks"),
];

struct ExecProgram<'a> {
    program: &'a str,
    args: &'a [String],
    cmd_verbatim: bool,
    inline: Option<(&'a str, &'a [String])>,
    /// The file mise runs, when the task is one: a task file, or the copy
    /// of a `#!` run script. `program` is its interpreter when a shell runs it.
    script_file: Option<&'a Path>,
    /// Whether the spawned process is an actual Nusage (`nus`) handler.
    is_nusage: bool,
}

fn is_nusage_program(program: &str) -> bool {
    crate::path::program_stem(Path::new(program)).as_deref() == Some("nus")
}

fn shell_runs_nusage(shell: &[String], words: EnvWords) -> bool {
    let Some(resolved) = resolve_env(shell, words) else {
        return false;
    };
    resolved
        .first()
        .is_some_and(|program| is_nusage_program(program))
}

fn shebang_line_runs_nusage(first_line: &str) -> bool {
    let Some(shebang) = crate::file::strip_utf8_bom(first_line).strip_prefix("#!") else {
        return false;
    };
    let words: Vec<String> = shebang.split_whitespace().map(str::to_string).collect();
    shell_runs_nusage(&words, EnvWords::Shebang)
}

fn file_shebang_runs_nusage(file: &Path) -> bool {
    use std::io::{BufRead, BufReader};
    let Ok(f) = std::fs::File::open(file) else {
        return false;
    };
    let mut reader = BufReader::new(f);
    let mut first_line = String::new();
    if reader.read_line(&mut first_line).is_err() {
        return false;
    }
    shebang_line_runs_nusage(&first_line)
}

fn inline_shell_runs_nusage(task: &Task, run_shell: Option<&str>) -> Result<bool> {
    let shell = match task.shell()? {
        Some(shell) => shell,
        None => super::shell::inline_shell(run_shell)?,
    };
    Ok(shell_runs_nusage(&shell, EnvWords::Separate))
}

fn file_runs_nusage(file: &Path, task: &Task) -> Result<bool> {
    if runs_without_a_shell(file) {
        Ok(file_shebang_runs_nusage(file))
    } else {
        let shell = file_task_shell(file, task)?;
        Ok(shell_runs_nusage(&shell, EnvWords::Separate))
    }
}

fn shebang_script_runs_nusage(script: &str, task: &Task) -> Result<bool> {
    let first_line = script.lines().next().unwrap_or_default();
    if cfg!(unix) && !Settings::get().use_file_shell_for_executable_tasks {
        return Ok(shebang_line_runs_nusage(first_line));
    }
    if let Some(shell) = task.shell()? {
        return Ok(shell_runs_nusage(&shell, EnvWords::Separate));
    }
    if let Some(shell) = super::shell::shebang_line_shell(first_line) {
        return Ok(shell_runs_nusage(&shell, EnvWords::Separate));
    }
    Ok(shell_runs_nusage(
        &Settings::get().default_file_shell()?,
        EnvWords::Separate,
    ))
}

/// Whether `task` executes an actual Nusage (`nus`) handler that receives
/// resolved [`TaskContext`] metadata directly.
pub(in crate::task) async fn task_runs_nusage(
    task: &Task,
    config: &Arc<Config>,
    task_file: Option<&Path>,
    run_shell: Option<&str>,
) -> Result<bool> {
    if let Some(file) = task_file {
        return file_runs_nusage(file, task);
    }
    if task.file.is_some() {
        return match task.file_path(config).await? {
            Some(file) => file_runs_nusage(&file, task),
            None => Ok(false),
        };
    }
    let mut inline_is_nusage = None;
    for entry in task.run() {
        let scripts: &[String] = match entry {
            crate::task::RunEntry::Script(script) => std::slice::from_ref(script),
            crate::task::RunEntry::Parallel { parallel } => parallel.as_slice(),
            crate::task::RunEntry::SingleTask { .. } | crate::task::RunEntry::TaskGroup { .. } => {
                continue;
            }
        };
        for script in scripts {
            let trimmed = script.trim_start();
            if trimmed.starts_with("#!") {
                if shebang_script_runs_nusage(trimmed, task)? {
                    return Ok(true);
                }
            } else {
                let is_nusage = match inline_is_nusage {
                    Some(v) => v,
                    None => {
                        let v = inline_shell_runs_nusage(task, run_shell)?;
                        inline_is_nusage = Some(v);
                        v
                    }
                };
                if is_nusage {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// Strip stale `"task"` metadata from an inherited `NUS_MISE` payload that was
/// not configured by this task's own environment.
///
/// When `"task"` was the only field (i.e. Mise synthesized `NUS_MISE` for a
/// parent Nusage task), remove `NUS_MISE` (and a default empty `NUS_MISE_VARS`)
/// altogether so non-Nusage children, `skip_if`, `command_inputs`, and cache
/// keys never observe a parent task's identity or transient changes.
/// User-configured or caller-supplied payloads without `"task"` (such as the
/// stock control `NUS_MISE='{}' NUS_MISE_VARS='[]'` or legacy `[env] NUS_MISE`)
/// are left intact.
pub(super) fn strip_inherited_nusage_task_metadata(
    env: &mut BTreeMap<String, String>,
    env_remove: &mut BTreeSet<String>,
    mise_env_keys: &BTreeSet<String>,
) {
    let declared = |target: &str| {
        mise_env_keys
            .iter()
            .any(|key| mise_util::env::env_key_eq(key, target))
    };
    if declared(NUS_MISE_ENV) {
        return;
    }
    let Some(existing_key) = env
        .keys()
        .find(|key| mise_util::env::env_key_eq(key, NUS_MISE_ENV))
        .cloned()
    else {
        return;
    };
    let Some(raw) = env.get(&existing_key) else {
        return;
    };
    let Ok(serde_json::Value::Object(mut obj)) = serde_json::from_str::<serde_json::Value>(raw)
    else {
        return;
    };
    if obj.remove("task").is_none() {
        return;
    }
    if obj.is_empty() {
        env.retain(|key, _| !mise_util::env::env_key_eq(key, NUS_MISE_ENV));
        env_remove.insert(NUS_MISE_ENV.to_string());
        if !declared(NUS_MISE_VARS_ENV) {
            let is_empty_vars = env
                .iter()
                .find(|(key, _)| mise_util::env::env_key_eq(key, NUS_MISE_VARS_ENV))
                .is_some_and(|(_, value)| value.trim() == "[]");
            if is_empty_vars {
                env.retain(|key, _| !mise_util::env::env_key_eq(key, NUS_MISE_VARS_ENV));
                env_remove.insert(NUS_MISE_VARS_ENV.to_string());
            }
        }
    } else if let Ok(serialized) = serde_json::to_string(&serde_json::Value::Object(obj)) {
        env.insert(existing_key, serialized);
    }
}

fn strip_inherited_nusage_env(
    env: &BTreeMap<String, String>,
    filtered: &mut BTreeMap<String, String>,
) {
    for key in [NUS_MISE_ENV, NUS_MISE_VARS_ENV] {
        if !env.keys().any(|k| mise_util::env::env_key_eq(k, key)) {
            filtered.retain(|k, _| !mise_util::env::env_key_eq(k, key));
        }
    }
}

fn child_env_value_with<'a>(
    env: &'a BTreeMap<String, String>,
    env_remove: &BTreeSet<String>,
    deny_env: bool,
    target: &str,
    host_env: &impl Fn(&str) -> Option<String>,
) -> Option<Cow<'a, str>> {
    if let Some((_, value)) = env
        .iter()
        .find(|(key, _)| mise_util::env::env_key_eq(key, target))
    {
        return Some(Cow::Borrowed(value.as_str()));
    }
    if !deny_env
        && !env_remove
            .iter()
            .any(|key| mise_util::env::env_key_eq(key, target))
    {
        return host_env(target).map(Cow::Owned);
    }
    None
}

fn child_env_value<'a>(
    env: &'a BTreeMap<String, String>,
    env_remove: &BTreeSet<String>,
    deny_env: bool,
    target: &str,
) -> Option<Cow<'a, str>> {
    child_env_value_with(env, env_remove, deny_env, target, &|key| {
        std::env::var(key).ok()
    })
}

/// Build the safe, resolved `$mise.task` JSON object for a Nusage handler from
/// [`TaskContext`], omitting any keys that Nusage's `mise_host::project` will
/// already populate from native `MISE_TASK_*` variables present in the child's
/// environment so Nusage never errors on duplicate keys.
fn nusage_task_context_object(
    task_ctx: &TaskContext,
    has_child_env: impl Fn(&str) -> bool,
) -> Result<serde_json::Map<String, serde_json::Value>> {
    let serde_json::Value::Object(mut task_obj) = serde_json::to_value(task_ctx)? else {
        unreachable!("TaskContext always serializes to a JSON object");
    };
    for &(env_key, task_field) in NUSAGE_NATIVE_TASK_ENV_FIELDS {
        if has_child_env(env_key) {
            task_obj.remove(task_field);
        }
    }
    Ok(task_obj)
}

/// Attach transient invocation change evidence onto a Nusage `$mise.task`
/// object, writing an explicit JSON `null` when no comparison is available.
fn attach_nusage_task_changes(
    task_obj: &mut serde_json::Map<String, serde_json::Value>,
    changes: Option<&TaskChanges>,
) -> Result<()> {
    let value = match changes {
        Some(changes) => serde_json::to_value(changes)?,
        None => serde_json::Value::Null,
    };
    task_obj.insert("changes".to_string(), value);
    Ok(())
}

/// Deliver resolved task metadata (and transient change evidence) to an actual
/// Nusage handler through the existing `NUS_MISE` / `NUS_MISE_VARS` protocol.
///
/// Preserves non-task fields from an existing valid JSON `NUS_MISE` object and
/// any existing `NUS_MISE_VARS` binding for legacy compatibility, while always
/// replacing `NUS_MISE.task` with the current task's fresh context. Malformed
/// user-supplied `NUS_MISE` values are left untouched for Nusage to reject.
fn apply_nusage_task_env_with(
    env: &mut BTreeMap<String, String>,
    env_remove: &mut BTreeSet<String>,
    deny_env: bool,
    task_obj: serde_json::Map<String, serde_json::Value>,
    host_env: &impl Fn(&str) -> Option<String>,
) -> Result<()> {
    let existing_mise = child_env_value_with(env, env_remove, deny_env, NUS_MISE_ENV, host_env)
        .map(Cow::into_owned);
    let mut payload = match existing_mise.as_deref() {
        None => serde_json::Map::new(),
        Some(raw) => match serde_json::from_str::<serde_json::Value>(raw) {
            Ok(serde_json::Value::Object(map)) => map,
            _ => return Ok(()),
        },
    };
    payload.insert("task".to_string(), serde_json::Value::Object(task_obj));

    let serialized = serde_json::to_string(&serde_json::Value::Object(payload))?;
    env.retain(|key, _| !mise_util::env::env_key_eq(key, NUS_MISE_ENV));
    env_remove.retain(|key| !mise_util::env::env_key_eq(key, NUS_MISE_ENV));
    env.insert(NUS_MISE_ENV.to_string(), serialized);

    if child_env_value_with(env, env_remove, deny_env, NUS_MISE_VARS_ENV, host_env).is_none() {
        env_remove.retain(|key| !mise_util::env::env_key_eq(key, NUS_MISE_VARS_ENV));
        env.insert(NUS_MISE_VARS_ENV.to_string(), "[]".to_string());
    }
    Ok(())
}

fn apply_nusage_task_env(
    env: &mut BTreeMap<String, String>,
    env_remove: &mut BTreeSet<String>,
    deny_env: bool,
    task_obj: serde_json::Map<String, serde_json::Value>,
) -> Result<()> {
    apply_nusage_task_env_with(env, env_remove, deny_env, task_obj, &|key| {
        std::env::var(key).ok()
    })
}

/// Whether output must go through the redactor: a configured `redact` entry, or a value this
/// task was granted. A task without a grant holds no inherited secret (M2 strips them), so a
/// nested run keeps stdin and the terminal.
fn needs_redaction(config_redactions: bool, has_values: bool) -> bool {
    config_redactions || has_values
}

/// Raw output cannot be forced on a task that receives secret values: it needs the task's
/// own `raw`/`interactive` and a real terminal on both ends.
fn task_raw(has_values: bool, wants_raw: bool, task_wants_raw: bool, attended: bool) -> bool {
    if has_values {
        task_wants_raw && attended
    } else {
        wants_raw
    }
}

/// Push a failure onto `failed`, returning whether an earlier one was already
/// there. See [`TaskExecutor::add_failed_task`].
/// `filter_env` reads allowed names back from mise's own environment, which holds the report
/// path of the `mise run` that started this one. `env` has that name only when the config or
/// the task set it, so a name `env` lacks came from there and is dropped.
pub(super) fn strip_inherited_report_file(
    env: &BTreeMap<String, String>,
    filtered: &mut BTreeMap<String, String>,
) {
    let report_env = crate::task::run_report::REPORT_FILE_ENV;
    if !env
        .keys()
        .any(|key| mise_util::env::env_key_eq(key, report_env))
    {
        filtered.retain(|key, _| !mise_util::env::env_key_eq(key, report_env));
    }
}

impl TaskExecutor {
    pub(super) async fn exec_script(
        &self,
        script: &str,
        args: &[String],
        ctx: TaskExecContext<'_>,
    ) -> Result<()> {
        let config = Config::get().await?;
        let script = script.trim_start();
        let display_script = self.display_script_with_args(script, args, ctx.task, &config)?;
        // For display, skip leading shebang/blank/`set ...` boilerplate and join
        // backslash-continued lines so the header shows the first real command as a
        // single logical line (see display_first_command). When show_full_cmd is set,
        // keep the whole script instead — the reduction would otherwise discard every
        // line past the first command, making the setting a no-op (#10469, #9844).
        let display_script = if Settings::get().task.show_full_cmd {
            display_script
        } else {
            display_first_command(&display_script)
        };
        let cmd = match display_script.is_empty() {
            true => "$".to_string(),
            false => format!("$ {display_script}"),
        };
        ctx.run_log.push(config.redact(&cmd).trim());
        if !self.quiet(Some(ctx.task)) {
            let msg = style::ebold(trunc(ctx.prefix, config.redact(&cmd).trim()))
                .bright()
                .to_string();
            self.eprint(ctx.task, ctx.prefix, &msg)
        }

        if script.starts_with("#!") {
            // The rendered script can hold secrets that templates put there, so
            // other users must not be able to enter its directory while it runs.
            #[cfg(unix)]
            let dir = {
                use std::os::unix::fs::PermissionsExt;
                tempfile::Builder::new()
                    .permissions(std::fs::Permissions::from_mode(0o700))
                    .tempdir()?
            };
            #[cfg(not(unix))]
            let dir = tempfile::tempdir()?;
            let file = dir.path().join("script");
            tokio::fs::write(&file, script.as_bytes()).await?;
            file::make_executable(&file)?;
            self.exec_with_text_file_busy_retry(&file, args, ctx).await
        } else {
            let (program, shell_args, cmd_verbatim) =
                self.get_cmd_program_and_args(script, ctx.task, args)?;
            let is_nusage = inline_shell_runs_nusage(ctx.task, self.shell.as_deref())?;
            self.exec_program(
                ExecProgram {
                    program: &program,
                    args: &shell_args,
                    cmd_verbatim,
                    inline: Some((script, args)),
                    script_file: None,
                    is_nusage,
                },
                ctx,
            )
            .await
        }
    }

    pub(super) async fn resolve_cache_command_inputs(
        &self,
        task: &Task,
        config: &Arc<Config>,
        resolved_env: &BTreeMap<String, String>,
        // A cleanup task's probes are part of it: the failure kill spares them too.
        allow_during_interruption: bool,
    ) -> Result<Vec<CommandInput>> {
        let cache = task.cache.as_ref().expect("cache must be configured");
        if cache.command_inputs.is_empty() {
            return Ok(Vec::new());
        }
        let root = task_cwd(task, config).await?;
        let sandbox = self
            .build_sandbox_for_task(task, config, SandboxUse::Probe)
            .await?;
        let filtered_env = if sandbox.is_active() {
            let mut filtered = sandbox.filter_env(resolved_env);
            // filter_env reads allowed names back from mise's own process
            // environment, which still holds inherited secrets. A task that receives
            // secrets has no artifact cache, so grants never reach command inputs.
            mise_util::env::strip_inherited_secrets_for_child(&mut filtered, &mut BTreeSet::new());
            strip_inherited_report_file(resolved_env, &mut filtered);
            strip_inherited_nusage_env(resolved_env, &mut filtered);
            filtered
        } else {
            resolved_env.clone()
        };
        let timeout = task
            .timeout
            .as_ref()
            .and_then(|value| match duration::parse_duration(value) {
                Ok(timeout) => Some(timeout),
                Err(err) => {
                    warn!("invalid timeout {:?} for task {}: {err}", value, task.name);
                    None
                }
            })
            .unwrap_or(COMMAND_INPUT_TIMEOUT);
        let mut inputs = Vec::with_capacity(cache.command_inputs.len());
        for command in &cache.command_inputs {
            if command.trim().is_empty() {
                eyre::bail!(
                    "task {} cache command input must not be empty: {command:?}",
                    task.name
                );
            }
            let (program, args, cmd_verbatim) =
                self.get_cmd_program_and_args(command, task, &[])?;
            // The same refusal as in `exec_program`, and it matters more here: these commands feed
            // the cache key, so running them from C:\Windows would hash the wrong directory's
            // answer. Measured on 2026.8.6 with the project on a UNC share — a `command_inputs`
            // entry reading a file that exists in the project fails, while the same config on a
            // local path succeeds. `--dry-run` does not reach here (see the cache branch in
            // `run_task`), so there is nothing to exempt.
            #[cfg(windows)]
            if cmd_shell_cannot_use_dir(&program, &root) {
                eyre::bail!("{}", unc_working_dir_error(&root));
            }
            #[cfg(not(windows))]
            let _ = cmd_verbatim;
            let program = program.to_executable();
            #[cfg(windows)]
            let program = crate::path::resolve_posix_shell_program_path(&program, &filtered_env)
                .unwrap_or(program);
            let runner = CmdLineRunner::new(program);
            #[cfg(windows)]
            let runner = if cmd_verbatim {
                args.iter().fold(runner, |runner, arg| runner.raw_arg(arg))
            } else {
                runner.args(&args)
            };
            #[cfg(not(windows))]
            let runner = runner.args(&args);
            let mut runner = runner
                .current_dir(&root)
                .env_clear()
                .envs(&filtered_env)
                .with_timeout(timeout)
                .with_sandbox(sandbox.clone())
                .spare_from_failure_kill(allow_during_interruption)
                .optimize_inline(command, &[], self.implicit_inline_shell(task));
            runner.apply_sandbox().await?;
            let (stdout_hash, stderr_hash) = runner
                .execute_hashes_async(COMMAND_INPUT_MAX_OUTPUT_BYTES)
                .await
                .wrap_err_with(|| {
                    format!("task {} cache command input failed: {command:?}", task.name)
                })?;
            inputs.push(CommandInput {
                command: command.clone(),
                stdout_hash,
                stderr_hash,
            });
        }
        Ok(inputs)
    }

    /// Run the task on the host of `mise run --on`: send what it reads, run it there with
    /// its output handled like a local task's, and bring its declared outputs back.
    pub(super) async fn exec_on_host(
        &self,
        config: &Arc<Config>,
        host: &crate::task::task_remote_exec::RemoteExec,
        dependencies: &[Task],
        guard: &mut Option<RuntimeLockGuard<'static>>,
        ctx: TaskExecContext<'_>,
    ) -> Result<()> {
        let task = ctx.task;
        let header = format!("$ mise run {} (on {})", task.display_name, host.name());
        ctx.run_log.push(config.redact(&header).trim());
        if !self.quiet(Some(task)) {
            let cmd = style::ebold(&header).bright().to_string();
            let cmd = trunc(ctx.prefix, config.redact(&cmd).trim());
            self.eprint(task, ctx.prefix, &cmd);
        }
        if guard.is_none() && !ctx.covered.is_covered() {
            *guard = Some(acquire_runtime_lock(task.interactive).await);
        }
        remove_auto_output(task, config).await?;
        let job = host.start(config, task, dependencies, ctx.env).await?;
        let on_host = TaskExecContext {
            on_host: true,
            ..ctx
        };
        if let Err(err) = self
            .exec_program(
                ExecProgram {
                    program: &job.program,
                    args: &job.args,
                    cmd_verbatim: false,
                    inline: None,
                    script_file: None,
                    is_nusage: false,
                },
                on_host,
            )
            .await
        {
            // What ended is the SSH client. A `timeout` ends it alone, so the task may
            // still run on the host, in the directory a next attempt and the other
            // tasks of the run use. An interrupted run stops them all as it closes.
            if !crate::ui::ctrlc::is_cancelled() {
                host.stop(&job).await;
            }
            return Err(err);
        }
        Self::check_interruption(ctx.allow_during_interruption)?;
        // What a host built is not what any cache key of this machine describes, also
        // when this run does not look at the cache (`--task-cache off`) and so has no
        // key to clear the marker through. Before the outputs are replaced: with the
        // marker left, a later run would take the host's outputs for its own.
        TaskArtifactCache::forget_current(task, config)
            .await
            .wrap_err_with(|| {
                format!(
                    "task {} ran on {}, but its artifact cache state could not be cleared, so its outputs were not fetched",
                    task.name,
                    host.name()
                )
            })?;
        host.finish(config, task, job).await?;
        Ok(())
    }

    pub(super) async fn exec_file(
        &self,
        config: &Arc<Config>,
        file: &Path,
        guard: &mut Option<RuntimeLockGuard<'static>>,
        ctx: TaskExecContext<'_>,
    ) -> Result<()> {
        let args = ctx.task.args.iter().cloned().collect_vec();

        let header = format!("$ {} {}", display_path(file), args.join(" "));
        ctx.run_log.push(config.redact(&header).trim());
        if !self.quiet(Some(ctx.task)) {
            let cmd = format!("{} {}", display_path(file), args.join(" "))
                .trim()
                .to_string();
            let cmd = style::ebold(format!("$ {cmd}")).bright().to_string();
            let cmd = trunc(ctx.prefix, config.redact(&cmd).trim());
            self.eprint(ctx.task, ctx.prefix, &cmd);
        }

        if guard.is_none() && !ctx.covered.is_covered() {
            *guard = Some(acquire_runtime_lock(ctx.task.interactive).await);
        }
        self.exec(file, &args, ctx).await
    }

    async fn exec(&self, file: &Path, args: &[String], ctx: TaskExecContext<'_>) -> Result<()> {
        if runs_without_a_shell(file) {
            let program = file.display().to_string();
            let is_nusage = file_shebang_runs_nusage(file);
            return self
                .exec_program(
                    ExecProgram {
                        program: &program,
                        args,
                        cmd_verbatim: false,
                        inline: None,
                        script_file: Some(file),
                        is_nusage,
                    },
                    ctx,
                )
                .await;
        }
        // Resolved once, from the file the user wrote, and then used for both decisions below.
        let shell = file_task_shell(file, ctx.task)?;
        let is_nusage = shell_runs_nusage(&shell, EnvWords::Separate);
        // Held, not dropped: the copy has to outlive the spawn below, and binding it here
        // is what keeps it on disk for exactly that long. See [`ps1_shim`].
        let shim = ps1_shim(file, &shell)?;
        let script = shim.as_deref().unwrap_or(file);
        let (program, args) = self.get_file_program_and_args(script, &shell, args)?;
        self.exec_program(
            ExecProgram {
                program: &program,
                args: &args,
                cmd_verbatim: false,
                inline: None,
                script_file: Some(script),
                is_nusage,
            },
            ctx,
        )
        .await
    }

    async fn exec_with_text_file_busy_retry(
        &self,
        file: &Path,
        args: &[String],
        ctx: TaskExecContext<'_>,
    ) -> Result<()> {
        const ETXTBUSY_RETRIES: usize = 3;
        const ETXTBUSY_SLEEP_MS: u64 = 50;

        let mut attempt = 0;
        loop {
            match self.exec(file, args, ctx).await {
                Ok(()) => break Ok(()),
                Err(err) if Self::is_text_file_busy(&err) && attempt < ETXTBUSY_RETRIES => {
                    attempt += 1;
                    trace!(
                        "retrying execution of {} after ETXTBUSY (attempt {}/{})",
                        display_path(file),
                        attempt,
                        ETXTBUSY_RETRIES
                    );
                    // Exponential backoff: 50ms, 100ms, 200ms
                    let sleep_ms = ETXTBUSY_SLEEP_MS * (1 << (attempt - 1));
                    tokio::time::sleep(Duration::from_millis(sleep_ms)).await;
                }
                Err(err) => break Err(err),
            }
        }
    }

    async fn exec_program(&self, target: ExecProgram<'_>, ctx: TaskExecContext<'_>) -> Result<()> {
        let ExecProgram {
            program,
            args,
            cmd_verbatim,
            inline,
            script_file,
            is_nusage,
        } = target;
        let TaskExecContext {
            task,
            env,
            env_remove,
            prefix,
            output_capture,
            run_log,
            allow_during_interruption,
            otel_span_cx,
            usage,
            secrets,
            covered: _,
            sandbox_tmp,
            on_host,
            on_spawn,
            retry,
            changes,
        } = ctx;

        if let Some(changes) = changes {
            trace!("task {} invocation changes: {:?}", task.name, changes);
        }

        let sandbox_tmp = sandbox_tmp.filter(|_| !on_host).map(|dir| dir.path());
        #[cfg(not(windows))]
        let _ = cmd_verbatim;
        // `program` is shadowed several times below — `to_executable`, POSIX-shell resolution,
        // audit wrapping — so keep the shell mise was asked to spawn for the working-directory
        // check further down. `cmd_verbatim` is not a substitute: it is only set for inline
        // scripts, and a file task can reach cmd.exe through windows_default_file_shell_args.
        #[cfg(windows)]
        let requested_program = program.to_string();
        let config = Config::get().await?;
        let program = program.to_executable();
        // Granted values were registered with the redactor when they were resolved.
        let redactions = config.redactions();
        let has_values = secrets.is_some_and(SpawnSecrets::has_values);
        let needs_redaction = needs_redaction(crate::config::has_config_redactions(), has_values);
        let wants_raw = self.raw(Some(task));
        let raw = task_raw(
            has_values,
            wants_raw,
            task.raw || task.interactive,
            console::user_attended() && console::user_attended_stderr(),
        );
        if has_values && wants_raw && !raw {
            if task.raw || task.interactive {
                let setting = if task.interactive {
                    "interactive"
                } else {
                    "raw"
                };
                warn_once!(
                    "task {} sets {setting} = true, but its output is not a terminal, so mise redacts its output and does not connect stdin",
                    task.name
                );
            } else {
                warn_once!(
                    "task {} receives secrets, so mise ignores --raw and the raw setting for it and redacts its output; set raw = true or interactive = true on the task to hand it the terminal (then its output is not redacted)",
                    task.name
                );
            }
        }
        let (mut sandbox, output_dirs) = if on_host {
            // The sandbox is for the task, not for the SSH client that reaches it.
            (SandboxConfig::default(), Vec::new())
        } else {
            Box::pin(self.build_sandbox_and_output_dirs(task, &config, SandboxUse::Run)).await?
        };
        let _created_output_dirs = task_cache_sandbox::CreatedDirs::create(&output_dirs)?;
        // Under `cache.sandbox` the shared temp directory is closed and the task
        // writes to its own. A `#!` run script is a file mise wrote to the
        // shared one, which the task has to read to start, whether it runs
        // directly or as the argument of a shell. Only that file is added: a
        // shell outside the system directories needs `allow_read`, which puts
        // it in the cache key.
        if let Some(dir) = sandbox_tmp {
            if let Some(script) = script_file {
                sandbox
                    .allow_read
                    .push(dunce::canonicalize(script).unwrap_or_else(|_| script.to_path_buf()));
            }
            sandbox.allow_write.push(dunce::canonicalize(dir)?);
        }
        if let Some(secrets) = secrets
            && sandbox.effective_deny_read()
        {
            // as_file secrets live in files mise wrote for this task
            sandbox.allow_read.extend(
                secrets
                    .file_paths()
                    .map(|p| dunce::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())),
            );
        }
        let sandbox_env;
        let env = if sandbox.is_active() {
            let mut filtered = sandbox.filter_env(env);
            // Lock names, not a secret: without them a nested `mise run` waits on its own
            // parent's lock.
            if let Some(locks) = env.get(task_lock::LOCKS_ENV) {
                filtered.insert(task_lock::LOCKS_ENV.to_string(), locks.clone());
            }
            keep_own_shard_env(env, &mut filtered);
            // filter_env reads allowed names back from mise's own process
            // environment, which still holds inherited secrets. `env_remove`
            // cannot undo this because the runner sets `env` afterwards.
            mise_util::env::strip_inherited_secrets_for_child(&mut filtered, &mut BTreeSet::new());
            strip_inherited_report_file(env, &mut filtered);
            strip_inherited_nusage_env(env, &mut filtered);
            if let Some(dir) = sandbox_tmp {
                filtered.insert("TMPDIR".to_string(), dir.to_string_lossy().into_owned());
            }
            sandbox_env = filtered;
            &sandbox_env
        } else {
            env
        };
        // Deliver resolved task context and transient change evidence only to actual
        // Nusage handlers, after cache-key computation and sandbox filtering, and
        // before secret grants are applied.
        let nusage_env;
        let nusage_env_remove;
        let (env, env_remove) = if is_nusage && !on_host && !self.dry_run {
            let deny_env = sandbox.effective_deny_env();
            let task_ctx = if child_env_value(env, env_remove, deny_env, "MISE_TASK_DIR").is_some()
            {
                task.task_context_with_dir(None)
            } else {
                task.task_context(&config).await?
            };
            let mut task_obj = nusage_task_context_object(&task_ctx, |key| {
                child_env_value(env, env_remove, deny_env, key).is_some()
            })?;
            attach_nusage_task_changes(&mut task_obj, changes)?;
            let mut e = env.clone();
            let mut r = env_remove.clone();
            apply_nusage_task_env(&mut e, &mut r, deny_env, task_obj)?;
            nusage_env = e;
            nusage_env_remove = r;
            (&nusage_env, &nusage_env_remove)
        } else {
            (env, env_remove)
        };
        // Grants go in last, after the sandbox filter and the inherited-secret strip: a
        // granted key that shares a name with an inherited one must survive both. The
        // marker carries names only, so it survives `deny_env` too.
        let granted_env;
        let granted_env_remove;
        let (env, env_remove) = if secrets.is_some() || self.secrets_denied.is_some() {
            let mut e = env.clone();
            let mut r = env_remove.clone();
            // a nested `mise run` keeps refusing grants, as it does under hooks
            if let Some(denied) = self.secrets_denied {
                e.insert(
                    crate::secrets::DENIED_MARKER.to_string(),
                    denied.marker().to_string(),
                );
            }
            if let Some(secrets) = secrets {
                secrets.apply(&mut e, &mut r);
                if has_values {
                    r.remove(mise_util::env::SECRET_KEYS_MARKER);
                    e.insert(
                        mise_util::env::SECRET_KEYS_MARKER.to_string(),
                        secrets.marker_value(),
                    );
                }
            }
            granted_env = e;
            granted_env_remove = r;
            (&granted_env, &granted_env_remove)
        } else {
            (env, env_remove)
        };
        // On Windows, resolve a POSIX shell to an absolute path before spawning it, so which
        // `bash` runs does not depend on how Win32 searches PATH. See discussion #6513.
        #[cfg(windows)]
        let program =
            crate::path::resolve_posix_shell_program_path(&program, env).unwrap_or(program);
        // strace records descendant argv, which would carry values
        let audit = if raw || self.dry_run || secrets.is_some() || on_host {
            None
        } else {
            TaskCacheAudit::prepare(task, &config).await?
        };
        let (program, args) = if let Some(audit) = &audit {
            audit.wrap(program, args)
        } else {
            (program, args.to_vec())
        };
        // A retry decided before another task failed starts no command once the run is
        // stopping for that failure. It fails like the attempt before it, not as an
        // interruption: the task ran, and its cleanup and history still apply. A failure
        // between this check and the spawn is caught once the command is registered, and
        // the command is stopped as the failure's sweep stops the others.
        let failed_tasks = self.failed_tasks.clone();
        let stops_retry = retry && !allow_during_interruption && !self.continue_on_error;
        let retry_stopped = move || stops_retry && !failed_tasks.lock().unwrap().is_empty();
        if retry_stopped() {
            bail!("not retried: the run is stopping because another task failed");
        }
        if let Some(on_spawn) = on_spawn {
            on_spawn();
        }
        let runner = CmdLineRunner::new(program.clone());
        // On Windows, `cmd_verbatim` means `args` are already wrapped for cmd.exe
        // and must be appended to the command line without std's MSVCRT-style
        // quoting (which would escape inner `"` as `\"` and break the command).
        // See `get_cmd_program_and_args` and discussion #9355.
        #[cfg(windows)]
        let runner = if cmd_verbatim {
            let runner = args.iter().fold(runner, |r, a| r.raw_arg(a));
            // The command line holds each forwarded arg escaped for cmd, which the redactor
            // cannot match, so it is shown as built from the redacted args.
            match inline {
                Some((script, forwarded)) if audit.is_none() && !forwarded.is_empty() => {
                    let redacted = forwarded.iter().map(|a| config.redact(a)).collect_vec();
                    runner.display_args(crate::path::cmd_verbatim_display_args(
                        &args, script, &redacted,
                    ))
                }
                _ => runner,
            }
        } else {
            runner.args(&args)
        };
        #[cfg(not(windows))]
        let runner = runner.args(&args);
        // Command inherits the current process environment in addition to the
        // explicit task env, so remove usage_* keys that argument parsing
        // intentionally cleared from the task env.
        let inherited_usage_keys = std::env::vars_os()
            .filter(|(key, _)| {
                let key = key.to_string_lossy();
                crate::task::is_usage_env_key(&key) && !crate::task::env_contains_key(env, &key)
            })
            .map(|(key, _)| key);
        let runner = inherited_usage_keys.fold(runner, |runner, key| runner.env_remove(key));
        let runner = env_remove
            .iter()
            .fold(runner, |runner, key| runner.env_remove(key));
        let mut cmd = runner
            .envs(env)
            .redact(redactions.deref().clone())
            .raw(raw)
            .with_sandbox(sandbox);
        if has_values && !raw {
            // redaction cannot be bypassed by the global raw setting
            cmd = cmd.never_raw();
        }
        if let Some((body, forwarded)) = inline {
            cmd = cmd
                .current_dir(task_cwd(task, &config).await?)
                .optimize_inline(
                    body,
                    forwarded,
                    audit.is_none() && self.implicit_inline_shell(task),
                );
        }
        if raw && needs_redaction {
            if task.interactive && !task.raw && !Settings::get().raw {
                hint!(
                    "interactive_redactions",
                    "interactive tasks bypass redactions—secrets may appear in terminal output",
                    ""
                );
            } else {
                hint!(
                    "raw_redactions",
                    "--raw will prevent mise from being able to use redactions",
                    ""
                );
            }
        }
        let output = self.output(Some(task));
        cmd.with_pass_signals();

        // Only tee output into the OTLP log pipeline when it is meant to be
        // seen and this process reads it. Under `raw` the child gets the
        // terminal directly, so the observers would never fire and the claim
        // path would invite a nested `mise run` to take over a stream nobody
        // is reading. The silent style is not exported either, whatever
        // selected it (`silent = true`, `--silent`, `--output silent`, a
        // task's `output`, or the `task.output` setting): the task cache and
        // the task log still pipe its streams, and the observers would fire.
        let forwards_output =
            self.output_forwarder.is_some() && !raw && output != TaskOutput::Silent;
        // Holds the claim directory for the lifetime of the command; dropping
        // it cleans up. See `otel::log_claim` for the hand-off protocol.
        // Failing to create it only costs the nested-run hand-off, which is no
        // reason to fail the task: nested output is then exported twice.
        let otel_claim_dir = forwards_output
            .then(|| {
                tempfile::tempdir()
                    .inspect_err(|err| debug!("otel: failed to create log claim dir: {err}"))
                    .ok()
            })
            .flatten();
        if forwards_output {
            let redacted_args: Vec<String> = task.args.iter().map(|a| config.redact(a)).collect();
            cmd = crate::otel::TaskOutputForwarder::attach_hooks(
                self.output_forwarder.as_ref(),
                &task.name,
                &redacted_args,
                otel_span_cx,
                otel_claim_dir
                    .as_ref()
                    .map(|dir| crate::otel::LogClaimWatcher::new(dir.path().to_path_buf())),
                crate::otel::ExportStreams {
                    stdout: !task.silent.suppresses_stdout(),
                    stderr: !task.silent.suppresses_stderr(),
                },
                cmd,
            );
        }

        // Task logs are opt-in (`task.logs`); off, nothing is piped or kept for them. On, the
        // log reads the streams only where mise already pipes them. `interleave` hands a task
        // without redactions the terminal itself, and piping it just to keep a log would
        // change what the task sees (colors, progress bars, isatty checks).
        let logs_output = Settings::get().task.logs
            && !raw
            && (!matches!(output, TaskOutput::Interleave | TaskOutput::Quiet)
                || needs_redaction
                || output_capture.is_some()
                || forwards_output);
        let captures_output = output_capture.is_some() || logs_output;

        match output {
            TaskOutput::Prefix => {
                if !task.silent.suppresses_stdout() {
                    cmd = cmd.with_on_stdout(|line| {
                        if console::colors_enabled() {
                            prefix_println!(prefix, "{line}\x1b[0m");
                        } else {
                            prefix_println!(prefix, "{line}");
                        }
                    });
                } else if captures_output {
                    cmd = cmd.with_on_stdout(|_| {});
                } else {
                    cmd = cmd.stdout(Stdio::null());
                }
                if !task.silent.suppresses_stderr() {
                    cmd = cmd.with_on_stderr(|line| {
                        if console::colors_enabled() {
                            self.eprint(task, prefix, &format!("{line}\x1b[0m"));
                        } else {
                            self.eprint(task, prefix, &line);
                        }
                    });
                } else if captures_output {
                    cmd = cmd.with_on_stderr(|_| {});
                } else {
                    cmd = cmd.stderr(Stdio::null());
                }
            }
            TaskOutput::Summary => {
                if !task.silent.suppresses_stdout() {
                    let handler = self.output_handler.clone();
                    let task_clone = task.clone();
                    let prefix_str = prefix.to_string();
                    cmd = cmd.with_on_stdout(move |line| {
                        handler.summary_stdout(&task_clone, &prefix_str, &line);
                    });
                } else if captures_output {
                    cmd = cmd.with_on_stdout(|_| {});
                } else {
                    cmd = cmd.stdout(Stdio::null());
                }
                if !task.silent.suppresses_stderr() {
                    let handler = self.output_handler.clone();
                    let task_clone = task.clone();
                    let prefix_str = prefix.to_string();
                    cmd = cmd.with_on_stderr(move |line| {
                        handler.summary_stderr(&task_clone, &prefix_str, &line);
                    });
                } else if captures_output {
                    cmd = cmd.with_on_stderr(|_| {});
                } else {
                    cmd = cmd.stderr(Stdio::null());
                }
            }
            TaskOutput::KeepOrder => {
                if !task.silent.suppresses_stdout() {
                    let state = self.output_handler.keep_order_state.clone();
                    let task_clone = task.clone();
                    let prefix_str = prefix.to_string();
                    cmd = cmd.with_on_stdout(move |line| {
                        state
                            .lock()
                            .unwrap()
                            .on_stdout(&task_clone, prefix_str.clone(), line);
                    });
                } else if captures_output {
                    cmd = cmd.with_on_stdout(|_| {});
                } else {
                    cmd = cmd.stdout(Stdio::null());
                }
                if !task.silent.suppresses_stderr() {
                    let state = self.output_handler.keep_order_state.clone();
                    let task_clone = task.clone();
                    let prefix_str = prefix.to_string();
                    cmd = cmd.with_on_stderr(move |line| {
                        state
                            .lock()
                            .unwrap()
                            .on_stderr(&task_clone, prefix_str.clone(), line);
                    });
                } else if captures_output {
                    cmd = cmd.with_on_stderr(|_| {});
                } else {
                    cmd = cmd.stderr(Stdio::null());
                }
            }
            TaskOutput::Replacing => {
                // Replacing mode shows a progress indicator unless both streams are suppressed
                if task.silent.suppresses_stdout() {
                    if captures_output {
                        cmd = cmd.with_on_stdout(|_| {});
                    } else {
                        cmd = cmd.stdout(Stdio::null());
                    }
                }
                if task.silent.suppresses_stderr() {
                    if captures_output {
                        cmd = cmd.with_on_stderr(|_| {});
                    } else {
                        cmd = cmd.stderr(Stdio::null());
                    }
                }
                // Show progress indicator except when both streams are fully suppressed
                if !task.silent.suppresses_both() {
                    let pr = self.output_handler.get_or_init_task_pr(task);
                    cmd = cmd.with_pr_arc(pr);
                }
            }
            TaskOutput::Timed => {
                if !task.silent.suppresses_stdout() {
                    let timed_outputs = self.output_handler.timed_outputs.clone();
                    cmd = cmd.with_on_stdout(move |line| {
                        timed_outputs
                            .lock()
                            .unwrap()
                            .insert(prefix.to_string(), (SystemTime::now(), vec![line]));
                    });
                } else if captures_output {
                    cmd = cmd.with_on_stdout(|_| {});
                } else {
                    cmd = cmd.stdout(Stdio::null());
                }
                if !task.silent.suppresses_stderr() {
                    cmd = cmd.with_on_stderr(|line| {
                        if console::colors_enabled() {
                            self.eprint(task, prefix, &format!("{line}\x1b[0m"));
                        } else {
                            self.eprint(task, prefix, &line);
                        }
                    });
                } else if captures_output {
                    cmd = cmd.with_on_stderr(|_| {});
                } else {
                    cmd = cmd.stderr(Stdio::null());
                }
            }
            TaskOutput::Silent => {
                if captures_output {
                    cmd = cmd.with_on_stdout(|_| {}).with_on_stderr(|_| {});
                } else {
                    cmd = cmd.stdout(Stdio::null()).stderr(Stdio::null());
                }
            }
            // `Quiet` is no longer returned by `output()` (verbosity is decoupled
            // from style; it maps to `Interleave`), but the variant still exists as
            // a config value so it's kept here for match exhaustiveness.
            TaskOutput::Quiet | TaskOutput::Interleave => {
                if has_values && !raw && std::io::stdin().is_terminal() {
                    let task_name = &task.name;
                    hint!(
                        "task_secrets_stdin",
                        "task {task_name} receives secrets, so mise redacts its output and does not connect stdin; set interactive = true on the task if it needs the terminal (its output is then not redacted)",
                        ""
                    );
                }
                if raw || !needs_redaction {
                    cmd = cmd.stdin(Stdio::inherit());
                }
                if output_capture.is_some() {
                    if task.silent.suppresses_stdout() {
                        cmd = cmd.with_on_stdout(|_| {});
                    }
                    if task.silent.suppresses_stderr() {
                        cmd = cmd.with_on_stderr(|_| {});
                    }
                } else if raw || !needs_redaction {
                    // Inheriting stdio hands the child the terminal directly,
                    // which would bypass the observer that tees lines to the
                    // collector — keep the pipe when log export is active.
                    if task.silent.suppresses_stdout() {
                        cmd = cmd.stdout(Stdio::null());
                    } else if !cmd.has_stdout_observer() {
                        cmd = cmd.stdout(Stdio::inherit());
                    }
                    if task.silent.suppresses_stderr() {
                        cmd = cmd.stderr(Stdio::null());
                    } else if !cmd.has_stderr_observer() {
                        cmd = cmd.stderr(Stdio::inherit());
                    }
                }
            }
        }
        if logs_output {
            let stdout = run_log.clone();
            let stderr = run_log.clone();
            cmd = cmd
                .with_stdout_observer(move |line| stdout.push(line))
                .with_stderr_observer(move |line| stderr.push(line));
        }
        if let Some(output_capture) = output_capture {
            let stdout = output_capture.clone();
            let stderr = output_capture.clone();
            cmd = cmd
                .with_stdout_observer(move |line| {
                    stdout
                        .lock()
                        .unwrap()
                        .push(TaskCacheOutput::Stdout(line.to_string()));
                })
                .with_stderr_observer(move |line| {
                    stderr
                        .lock()
                        .unwrap()
                        .push(TaskCacheOutput::Stderr(line.to_string()));
                });
        }
        let dir = task_cwd(task, &config).await?;
        if !dir.exists() {
            self.eprint(
                task,
                prefix,
                &format!(
                    "{} task directory does not exist: {}",
                    style::eyellow("WARN"),
                    display_path(&dir)
                ),
            );
        }
        // Not under `--dry-run`: nothing is spawned there, so a preview of what *would* run has no
        // reason to fail on where it would have run.
        #[cfg(windows)]
        if !self.dry_run && cmd_shell_cannot_use_dir(&requested_program, &dir) {
            eyre::bail!("{}", unc_working_dir_error(&dir));
        }
        cmd = cmd.current_dir(dir);
        if self.dry_run {
            return Ok(());
        }
        let effective_timeout =
            task.timeout
                .as_ref()
                .and_then(|s| match duration::parse_duration(s) {
                    Ok(d) => Some(d),
                    Err(e) => {
                        warn!("invalid timeout {:?} for task {}: {e}", s, task.name);
                        None
                    }
                });
        if let Some(timeout) = effective_timeout {
            cmd = cmd.with_timeout(timeout);
        }
        if let Some(usage) = usage {
            cmd = cmd.record_usage(usage.clone());
        }
        // Apply sandbox async (DNS resolution for macOS) before spawning.
        cmd.apply_sandbox().await?;
        // The run replaces the task's log only once its process started: a run cancelled
        // first, or whose program is missing or not executable, keeps the last log.
        let spawned_log = run_log.clone();
        let result = cmd
            // Cleanup the run owes keeps running when another task fails.
            .spare_from_failure_kill(allow_during_interruption)
            .stop_once_registered_if(retry_stopped)
            .with_on_spawn(move || spawned_log.mark_spawned(logs_output))
            .execute_async_with_cancel_check(|| {
                !allow_during_interruption && crate::ui::ctrlc::is_cancelled()
            })
            .await;
        if let Some(audit) = audit {
            audit.report(task).await;
        }
        result?;
        trace!("{prefix} exited successfully");
        Ok(())
    }

    #[cfg(unix)]
    fn is_text_file_busy(err: &Report) -> bool {
        err.chain().any(|cause| {
            if let Some(io_err) = cause.downcast_ref::<std::io::Error>()
                && let Some(code) = io_err.raw_os_error()
            {
                // ETXTBUSY (Text file busy) on Unix
                return code == Errno::ETXTBSY as i32;
            }
            false
        })
    }

    #[cfg(not(unix))]
    #[allow(unused_variables)]
    fn is_text_file_busy(err: &Report) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env_diff::EnvDiff;

    #[test]
    fn needs_redaction_truth_table() {
        for (cfg, values, want) in [
            (false, false, false),
            (true, false, true),
            (false, true, true),
            (true, true, true),
        ] {
            assert_eq!(needs_redaction(cfg, values), want);
        }
    }

    #[test]
    fn raw_decision_table() {
        // (has_values, flag/setting wants raw, task.raw or interactive, terminal) -> raw
        for (has_values, wants_raw, task_raw_flag, tty, want) in [
            // without grants the usual rule applies
            (false, true, false, false, true),
            (false, false, false, true, false),
            // with grants a global flag or setting cannot take redaction away
            (true, true, false, true, false),
            (true, true, false, false, false),
            // the task's own raw/interactive works on a terminal only
            (true, true, true, true, true),
            (true, true, true, false, false),
            (true, false, true, true, true),
            (true, false, false, true, false),
        ] {
            assert_eq!(
                task_raw(has_values, wants_raw, task_raw_flag, tty),
                want,
                "{has_values} {wants_raw} {task_raw_flag} {tty}"
            );
        }
    }

    #[test]
    fn applying_grants_leaves_mise_diff_alone() {
        let original = crate::env_diff::EnvMap::from([("PATH".to_string(), "/bin".to_string())]);
        let mut final_env = original.clone();
        final_env.insert("FOO".into(), "bar".into());
        let diff = EnvDiff::from_final_env(&original, &final_env)
            .serialize()
            .unwrap();
        let mut env = final_env;
        env.insert("__MISE_DIFF".into(), diff.clone());
        let mut env_remove = BTreeSet::from(["DEPLOY_KEY".to_string()]);
        let secrets = SpawnSecrets::for_test(&[("DEPLOY_KEY", "deploy-s3cr3t")]);
        secrets.apply(&mut env, &mut env_remove);
        assert_eq!(env["__MISE_DIFF"], diff);
        assert_eq!(env["DEPLOY_KEY"], "deploy-s3cr3t");
        assert!(!env_remove.contains("DEPLOY_KEY"));
        let decoded = EnvDiff::deserialize(&env["__MISE_DIFF"]).unwrap();
        let keys: Vec<String> = decoded
            .to_patches()
            .iter()
            .map(|p| format!("{p:?}"))
            .collect();
        assert!(keys.iter().all(|k| !k.contains("DEPLOY_KEY")), "{keys:?}");
    }

    #[test]
    fn nusage_handler_detection_scopes_to_actual_nus_handlers() {
        for shebang in [
            "#!/usr/bin/env nus\n",
            "\u{feff}#!/usr/bin/env nus\r\n",
            "#! /usr/bin/env nus\n",
            "#!/usr/bin/env -S nus\n",
            "#!/usr/bin/env -S FOO=1 nus\n",
            "#!/usr/local/bin/nus\n",
            "#!/usr/bin/env nus.exe\n",
        ] {
            assert!(
                shebang_line_runs_nusage(shebang),
                "expected nusage shebang: {shebang:?}"
            );
        }
        for shebang in [
            "#!/usr/bin/env nu\n",
            "#!/usr/bin/env bash\n",
            "#!/bin/sh\n",
            "#!/usr/bin/env -S FOO='a b' nus\n",
            "echo hi\n",
        ] {
            assert!(
                !shebang_line_runs_nusage(shebang),
                "did not expect nusage shebang: {shebang:?}"
            );
        }

        for shell in [
            vec!["nus".to_string()],
            vec!["/opt/bin/nus".to_string(), "-c".to_string()],
            vec!["env".to_string(), "nus".to_string(), "-c".to_string()],
            vec![r"C:\bin\nus.exe".to_string(), "-c".to_string()],
        ] {
            assert!(
                shell_runs_nusage(&shell, EnvWords::Separate),
                "expected nusage shell: {shell:?}"
            );
        }
        for shell in [
            vec!["nu".to_string(), "-c".to_string()],
            vec!["sh".to_string(), "-c".to_string()],
            vec!["bash".to_string()],
            vec!["env".to_string(), "bash".to_string(), "-c".to_string()],
            vec![],
        ] {
            assert!(
                !shell_runs_nusage(&shell, EnvWords::Separate),
                "did not expect nusage shell: {shell:?}"
            );
        }

        // A file literally named `nus` whose shebang invokes bash is not a Nusage handler.
        let tmp = tempfile::tempdir().unwrap();
        let fake_nus = tmp.path().join("nus");
        std::fs::write(&fake_nus, "#!/usr/bin/env bash\necho hi\n").unwrap();
        assert!(!file_shebang_runs_nusage(&fake_nus));

        let real_nus = tmp.path().join("inspect.nu");
        std::fs::write(&real_nus, "#!/usr/bin/env nus\n$mise.task\n").unwrap();
        assert!(file_shebang_runs_nusage(&real_nus));
    }

    #[test]
    fn nusage_task_context_avoids_duplicate_native_keys_and_redacts_secrets() {
        use crate::config::config_file::mise_toml::EnvList;
        use crate::config::env_directive::EnvDirective;
        use crate::task::RunEntry;
        use indexmap::IndexMap;
        use mise_config::task::{TaskDep, TaskOutputs, TaskSecrets};
        use std::path::PathBuf;

        let task = Task {
            name: "report".into(),
            display_name: "report".into(),
            description: "Report on one item".into(),
            tags: vec!["query".into()],
            config_source: PathBuf::from("/repo/mise.toml"),
            depends: vec![TaskDep {
                task: "lookup".into(),
                args: vec!["dep-arg-sentinel".into()],
                env: IndexMap::from([("DEP_PRIVATE".into(), "dep-env-sentinel".into())]),
                optional: false,
                tags: vec![],
            }],
            sources: vec!["src/*".into()],
            outputs: TaskOutputs::Files(vec!["result".into()]),
            file: Some(PathBuf::from("/repo/inspect.nu")),
            env: EnvList(vec![EnvDirective::Val(
                "PRIVATE".into(),
                "private-marker".into(),
                Default::default(),
            )]),
            run: vec![RunEntry::Script("echo secret-command-body".into())],
            skip_if: Some("test -f skip-body".into()),
            secrets: Some(serde_json::from_str::<TaskSecrets>(r#"["REPORT_SECRET"]"#).unwrap()),
            ..Default::default()
        };
        let ctx = task.task_context_with_dir(Some(PathBuf::from("/repo")));

        // When native MISE_TASK_* vars are present in child env, omit those keys so Nusage
        // does not fail with duplicate context fields; unrelated MISE_TASK_* keys do not strip.
        let present = |key: &str| {
            matches!(
                key,
                "MISE_TASK_NAME" | "MISE_TASK_FILE" | "MISE_TASK_DIR" | "MISE_TASK_DESCRIPTION"
            )
        };
        let obj = nusage_task_context_object(&ctx, present).unwrap();
        assert!(!obj.contains_key("name"));
        assert!(!obj.contains_key("file"));
        assert!(!obj.contains_key("dir"));
        assert_eq!(obj["description"], "Report on one item");
        assert_eq!(obj["tags"], serde_json::json!(["query"]));
        assert_eq!(obj["depends"], serde_json::json!(["lookup"]));
        assert!(!obj.contains_key("env"));
        assert!(!obj.contains_key("vars"));
        assert!(!obj.contains_key("run"));
        assert!(!obj.contains_key("secrets"));
        let encoded = serde_json::to_string(&obj).unwrap();
        for forbidden in [
            "private-marker",
            "dep-arg-sentinel",
            "dep-env-sentinel",
            "REPORT_SECRET",
            "secret-command-body",
            "skip-body",
        ] {
            assert!(!encoded.contains(forbidden), "leaked {forbidden}");
        }

        // Under deny_env where MISE_TASK_* are stripped, retain name/file/dir in NUS_MISE.task.
        let sandbox_obj = nusage_task_context_object(&ctx, |_| false).unwrap();
        assert_eq!(sandbox_obj["name"], "report");
        assert_eq!(sandbox_obj["file"], "/repo/inspect.nu");
        assert_eq!(sandbox_obj["dir"], "/repo");
    }

    #[test]
    fn nusage_task_env_preserves_legacy_replaces_stale_task_and_attaches_changes() {
        use crate::task::task_changes::{TaskOutputChanges, TaskSourceChanges};

        let task = Task {
            name: "record".into(),
            display_name: "record".into(),
            description: "Fresh child".into(),
            tags: vec!["child".into()],
            ..Default::default()
        };
        let ctx = task.task_context_with_dir(None);
        let no_host = |_: &str| None;

        // Cold native run without legacy exports gets NUS_MISE with explicit null changes
        // and default empty NUS_MISE_VARS.
        let mut obj = nusage_task_context_object(&ctx, |k| k == "MISE_TASK_NAME").unwrap();
        attach_nusage_task_changes(&mut obj, None).unwrap();
        let mut env = BTreeMap::new();
        let mut env_remove =
            BTreeSet::from([NUS_MISE_ENV.to_string(), NUS_MISE_VARS_ENV.to_string()]);
        apply_nusage_task_env_with(&mut env, &mut env_remove, false, obj, &no_host).unwrap();
        assert!(!env_remove.contains(NUS_MISE_ENV));
        assert!(!env_remove.contains(NUS_MISE_VARS_ENV));
        assert_eq!(env[NUS_MISE_VARS_ENV], "[]");
        let parsed: serde_json::Value = serde_json::from_str(&env[NUS_MISE_ENV]).unwrap();
        assert_eq!(parsed["task"]["description"], "Fresh child");
        assert_eq!(parsed["task"]["tags"], serde_json::json!(["child"]));
        assert!(parsed["task"].as_object().unwrap().contains_key("changes"));
        assert!(parsed["task"]["changes"].is_null());

        // Legacy NUS_MISE + NUS_MISE_VARS keep non-task fields and vars while replacing stale
        // task metadata and attaching exact transient changes.
        let changes = TaskChanges {
            sources: TaskSourceChanges {
                added: vec![],
                modified: vec!["src/value".into()],
                removed: vec!["src/spare".into()],
            },
            outputs: TaskOutputChanges { missing: vec![] },
            environment: vec!["MODE".into()],
        };
        let mut obj = nusage_task_context_object(&ctx, |k| k == "MISE_TASK_NAME").unwrap();
        attach_nusage_task_changes(&mut obj, Some(&changes)).unwrap();
        let mut legacy_env = BTreeMap::from([
            (
                NUS_MISE_ENV.to_string(),
                r#"{"config_root":"/repo","env":{},"mise_env":["dev"],"task":{"tags":["stale"],"description":"Old"}}"#
                    .to_string(),
            ),
            (
                NUS_MISE_VARS_ENV.to_string(),
                r#"[["channel","stable"]]"#.to_string(),
            ),
        ]);
        let mut legacy_remove = BTreeSet::new();
        apply_nusage_task_env_with(&mut legacy_env, &mut legacy_remove, false, obj, &no_host)
            .unwrap();
        assert_eq!(legacy_env[NUS_MISE_VARS_ENV], r#"[["channel","stable"]]"#);
        let parsed: serde_json::Value = serde_json::from_str(&legacy_env[NUS_MISE_ENV]).unwrap();
        assert_eq!(parsed["config_root"], "/repo");
        assert_eq!(parsed["mise_env"], serde_json::json!(["dev"]));
        assert_eq!(parsed["task"]["description"], "Fresh child");
        assert_eq!(parsed["task"]["tags"], serde_json::json!(["child"]));
        assert_eq!(
            parsed["task"]["changes"],
            serde_json::to_value(&changes).unwrap()
        );

        // Malformed user-supplied NUS_MISE is left untouched for Nusage to reject.
        let mut malformed_env = BTreeMap::from([(NUS_MISE_ENV.to_string(), "not-json".into())]);
        let obj = nusage_task_context_object(&ctx, |_| false).unwrap();
        apply_nusage_task_env_with(
            &mut malformed_env,
            &mut BTreeSet::new(),
            false,
            obj,
            &no_host,
        )
        .unwrap();
        assert_eq!(malformed_env[NUS_MISE_ENV], "not-json");
    }

    #[test]
    fn strip_inherited_nusage_task_metadata_clears_stale_parent_only() {
        let none_declared = BTreeSet::new();

        // Mise-synthesized parent payload is removed completely along with default empty vars.
        let mut env = BTreeMap::from([
            (
                NUS_MISE_ENV.to_string(),
                r#"{"task":{"tags":["parent"],"changes":null}}"#.to_string(),
            ),
            (NUS_MISE_VARS_ENV.to_string(), "[]".to_string()),
        ]);
        let mut env_remove = BTreeSet::new();
        strip_inherited_nusage_task_metadata(&mut env, &mut env_remove, &none_declared);
        assert!(!env.contains_key(NUS_MISE_ENV));
        assert!(!env.contains_key(NUS_MISE_VARS_ENV));
        assert!(env_remove.contains(NUS_MISE_ENV));
        assert!(env_remove.contains(NUS_MISE_VARS_ENV));

        // Legacy payload plus parent task strips only the stale task entry.
        let mut mixed = BTreeMap::from([
            (
                NUS_MISE_ENV.to_string(),
                r#"{"mise_env":["dev"],"task":{"tags":["parent"]}}"#.to_string(),
            ),
            (
                NUS_MISE_VARS_ENV.to_string(),
                r#"[["channel","stable"]]"#.to_string(),
            ),
        ]);
        let mut mixed_remove = BTreeSet::new();
        strip_inherited_nusage_task_metadata(&mut mixed, &mut mixed_remove, &none_declared);
        let parsed: serde_json::Value = serde_json::from_str(&mixed[NUS_MISE_ENV]).unwrap();
        assert_eq!(parsed, serde_json::json!({"mise_env": ["dev"]}));
        assert_eq!(mixed[NUS_MISE_VARS_ENV], r#"[["channel","stable"]]"#);
        assert!(mixed_remove.is_empty());

        // Stock control (`NUS_MISE='{}' NUS_MISE_VARS='[]'`) has no `task` key and stays intact.
        let mut stock = BTreeMap::from([
            (NUS_MISE_ENV.to_string(), "{}".to_string()),
            (NUS_MISE_VARS_ENV.to_string(), "[]".to_string()),
        ]);
        let mut stock_remove = BTreeSet::new();
        strip_inherited_nusage_task_metadata(&mut stock, &mut stock_remove, &none_declared);
        assert_eq!(stock[NUS_MISE_ENV], "{}");
        assert_eq!(stock[NUS_MISE_VARS_ENV], "[]");
        assert!(stock_remove.is_empty());

        // Task-declared NUS_MISE is left untouched even if it contains `task`.
        let mut declared_env = BTreeMap::from([(
            NUS_MISE_ENV.to_string(),
            r#"{"task":{"custom":true}}"#.to_string(),
        )]);
        let declared_keys = BTreeSet::from([NUS_MISE_ENV.to_string()]);
        strip_inherited_nusage_task_metadata(
            &mut declared_env,
            &mut BTreeSet::new(),
            &declared_keys,
        );
        assert_eq!(declared_env[NUS_MISE_ENV], r#"{"task":{"custom":true}}"#);
    }
}
