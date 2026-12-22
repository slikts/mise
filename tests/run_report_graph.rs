//! Graph detail for `mise run` reports
//!
//! `MISE_TASK_REPORT_DETAIL=graph mise run --report-file run.json verify`
//! keeps the v1 fields and adds `provenance.run_id`, `provenance.edges` and
//! an integer `id` on each scheduled task. Identify an occurrence by (run_id, id).
//! Retries stay on one occurrence. Two parents can call the same task separately.
//!
//! Edges point from the declaring occurrence to the target, including for
//! `depends_post`. A nested task's `provenance.parent` names its caller. An edge
//! to work already completed has resolution `completed_earlier`. If the target
//! is ambiguous, report `to: null` and the target name in `to_task`.
//!
//! `provenance.cache.cache_key` is the key used for a lookup when available.
//! A forced rebuild can produce different bytes with the same key.
//!
//! `--report-dir DIR` (or `MISE_TASK_REPORT_DIR`) publishes one complete JSON file
//! per run. Readers must never see a partial JSON document. A nested process
//! names its caller in `provenance.parent` as `<run_id>:<id>`. The explicit file
//! belongs to the outer run.
//!
//! Each test runs the real binary in an isolated project with POSIX task commands.
#![cfg(unix)]

use serde_json::{Value, json};
use std::collections::HashSet;
use std::fs;
use std::process::{Command, Stdio};
use tempfile::TempDir;

struct Project(TempDir);

impl Project {
    fn new(config: &str) -> Self {
        let root = tempfile::tempdir().unwrap();
        let project = root.path().join("project");
        fs::create_dir(&project).unwrap();
        fs::write(project.join("mise.toml"), config).unwrap();
        Self(root)
    }

    fn run(&self) -> Command {
        let root = self.0.path().canonicalize().unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_mise"));
        cmd.arg("run")
            .current_dir(root.join("project"))
            .stdin(Stdio::null())
            .env_clear()
            .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
            .env("HOME", root.join("home"))
            .env("MISE_CEILING_PATHS", &root)
            .env("MISE_TRUSTED_CONFIG_PATHS", &root)
            .env("MISE_OFFLINE", "1")
            .env("MISE_HISTORY_NOTIFY", "0");
        for name in ["CONFIG", "SYSTEM", "CACHE", "DATA", "STATE"] {
            cmd.env(format!("MISE_{name}_DIR"), root.join(name));
        }
        cmd
    }

    fn graph(&self) -> Command {
        let mut cmd = self.run();
        cmd.env("MISE_TASK_REPORT_DETAIL", "graph");
        cmd
    }

    fn report(&self, cmd: &mut Command, args: &[&str], code: i32) -> Value {
        let file = self.0.path().join("report.json");
        if file.exists() {
            fs::remove_file(&file).unwrap();
        }
        let output = cmd
            .arg("--report-file")
            .arg(&file)
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(code), "{output:?}");
        serde_json::from_slice(&fs::read(file).unwrap()).unwrap()
    }
}

#[test]
fn plain_report_keeps_the_v1_format_on_failure() {
    let p = Project::new("[tasks.bad]\nrun = 'exit 7'");
    let doc = p.report(&mut p.run(), &["bad"], 7);
    assert_eq!(doc["version"], 1);
    assert_eq!(tasks(&doc).len(), 1);
    assert_eq!(doc["status"], "failed");
    assert!(doc.get("provenance").is_none());
    let task = &doc["tasks"][0];
    assert_eq!(task["name"], "bad");
    assert_eq!(task["exit_code"], 7);
    assert!(task.get("id").is_none());
    assert!(task.get("provenance").is_none());
}

fn tasks(doc: &Value) -> &[Value] {
    doc["tasks"].as_array().unwrap()
}

fn task<'a>(doc: &'a Value, name: &str) -> &'a Value {
    let mut matching = tasks(doc).iter().filter(|t| t["name"] == name);
    let one = matching
        .next()
        .unwrap_or_else(|| panic!("missing {name}: {doc}"));
    assert!(matching.next().is_none(), "multiple occurrences of {name}");
    one
}

fn edges(doc: &Value) -> &[Value] {
    doc["provenance"]["edges"]
        .as_array()
        .expect("missing graph edges")
}

#[test]
fn the_second_call_starts_first_but_the_first_call_fails() {
    // The first gate can only release after the second leaf runs. The second
    // parent can only schedule its leaf after the first gate starts.
    let p = Project::new(
        r#"
[tasks.first]
env.CALLER = "first"
run = [{ task = "leaf" }]

[tasks.second]
env.CALLER = "second"
run = ['i=0; until test -f waiting; do i=$((i+1)); test "$i" -lt 200 || exit 99; sleep .05; done', { task = "leaf" }]

[tasks.gate]
run = '''
if test "$CALLER" = first; then
  touch waiting
  i=0
  until test -f done; do i=$((i+1)); test "$i" -lt 200 || exit 99; sleep .05; done
fi
'''

[tasks.leaf]
depends = ["gate"]
run = 'if test "$CALLER" = first; then exit 1; else touch done; fi'

[tasks.both]
depends = ["first", "second"]
"#,
    );
    let doc = p.report(
        &mut p.graph(),
        &["--jobs", "8", "--continue-on-error", "both"],
        1,
    );
    let leaves: Vec<_> = tasks(&doc).iter().filter(|t| t["name"] == "leaf").collect();
    assert_eq!(leaves.len(), 2);
    let ids: HashSet<_> = tasks(&doc)
        .iter()
        .map(|t| t["id"].as_u64().expect("missing occurrence ID"))
        .collect();
    assert_eq!(ids.len(), tasks(&doc).len());
    for (name, status, code) in [("first", "failed", 1), ("second", "passed", 0)] {
        let parent = &task(&doc, name)["id"];
        let leaf = leaves
            .iter()
            .find(|t| t["provenance"]["parent"] == *parent)
            .unwrap();
        assert_eq!(leaf["status"], status, "leaf called by {name}");
        assert_eq!(leaf["exit_code"], code);
        assert!(edges(&doc).iter().any(|e| e["from"] == *parent
            && e["kind"] == "run"
            && e["to"] == leaf["id"]
            && e["resolution"] == "scheduled"));
    }
}

#[test]
fn edges_point_from_the_declaring_task_to_the_resolved_occurrence() {
    let p = Project::new(
        r#"
[tasks.setup]
run = "true"
[tasks.peer]
run = "true"
[tasks.cleanup]
run = "true"
[tasks.verify]
depends = ["setup"]
wait_for = ["peer"]
depends_post = ["cleanup"]
run = [{task = "setup"}]
[tasks.all]
depends = ["verify", "peer"]
"#,
    );
    let doc = p.report(&mut p.graph(), &["all"], 0);
    let verify = &task(&doc, "verify")["id"];
    let actual: Vec<_> = edges(&doc)
        .iter()
        .filter(|e| &e["from"] == verify)
        .collect();
    assert_eq!(actual.len(), 4);
    for (kind, name, resolution) in [
        ("depends", "setup", "scheduled"),
        ("wait_for", "peer", "scheduled"),
        ("depends_post", "cleanup", "scheduled"),
        ("run", "setup", "completed_earlier"),
    ] {
        let target = &task(&doc, name)["id"];
        assert!(target.is_u64());
        assert!(
            actual
                .iter()
                .any(|e| e["kind"] == kind && &e["to"] == target && e["resolution"] == resolution),
            "missing {kind} to {name}: {actual:?}"
        );
    }
}

#[test]
fn reuse_does_not_guess_between_identical_earlier_calls() {
    let p = Project::new(
        r#"
[tasks.leaf]
run = "true"
[tasks.a]
run = [{task = "leaf"}]
[tasks.b]
depends = ["a"]
run = [{task = "leaf"}, {task = "leaf"}]
"#,
    );
    let doc = p.report(&mut p.graph(), &["b"], 0);
    let calls: Vec<_> = edges(&doc).iter().filter(|e| e["kind"] == "run").collect();
    assert_eq!(calls.len(), 3, "{doc}");
    let reused = calls
        .iter()
        .find(|e| e["resolution"] == "completed_earlier")
        .unwrap();
    let b = &task(&doc, "b")["id"];
    assert_eq!(&reused["from"], b);
    // Only b's first call can satisfy b's second one. A reporter that
    // has lost that information must leave the target unresolved.
    let target = reused.get("to").expect("missing edge target");
    if target.is_null() {
        assert_eq!(reused["to_task"], "leaf");
    } else {
        assert!(
            tasks(&doc).iter().any(|t| t["name"] == "leaf"
                && &t["id"] == target
                && &t["provenance"]["parent"] == b)
        );
    }
}

#[test]
fn restored_outputs_keep_the_lookup_key_and_a_fresh_skip_is_distinct() {
    let p = Project::new(
        r#"
[settings]
experimental = true
[tasks.gen]
tags = ["assets"]
sources = ["input"]
outputs = ["out/gen"]
cache = { enabled = true }
run = "mkdir -p out && cp input out/gen"
[tasks.fresh]
sources = ["input"]
outputs = ["out/fresh"]
run = "mkdir -p out && cp input out/fresh"
[tasks.all]
depends = ["gen", "fresh"]
"#,
    );
    let root = p.0.path().join("project");
    fs::write(root.join("input"), "sample").unwrap();
    let warm = p.report(&mut p.graph(), &["all"], 0);
    let before = task(&warm, "gen");
    assert_eq!(before["status"], "passed");
    let key = &before["provenance"]["cache"]["cache_key"];
    assert!(key.as_str().is_some_and(|s| !s.is_empty()));
    fs::remove_file(root.join("out/gen")).unwrap();
    let doc = p.report(&mut p.graph(), &["all"], 0);
    assert_eq!(fs::read_to_string(root.join("out/gen")).unwrap(), "sample");
    let cached = task(&doc, "gen");
    assert_eq!(cached["status"], "cached");
    let ctx = &cached["provenance"];
    assert_eq!(ctx["cache"]["cache_key"], *key);
    assert_eq!(ctx["cache"]["restored"], true);
    assert_eq!(ctx["tags"], json!(["assets"]));
    assert_eq!(ctx["dir"], json!(root.canonicalize().unwrap()));
    assert_eq!(
        ctx["config_source"],
        json!(root.join("mise.toml").canonicalize().unwrap())
    );
    assert!(ctx.get("inputs").is_none() && ctx.get("outputs").is_none());
    let skip = task(&doc, "fresh");
    assert_eq!(skip["status"], "skipped");
    assert_eq!(skip["provenance"]["cache"]["restored"], false);
}

#[test]
fn failure_preserves_output_redaction_and_the_unstarted_dependent() {
    let p = Project::new(
        r#"
[env]
PRIVATE_TOKEN = {value = "secret-marker", redact = true}
[tasks.bad]
run = "echo public-output; exit 7"
[tasks.after]
depends = ["bad"]
run = "exit 99"
"#,
    );
    let args = [
        "after",
        "--",
        "secret-marker",
        "https://user:pw-marker@example.org/",
    ];
    let plain = p.run().args(args).output().unwrap();
    let graph = p
        .graph()
        .args(["--report-file", "out.json"])
        .args(args)
        .output()
        .unwrap();
    assert_eq!(plain.status.code(), Some(7));
    assert_eq!(graph.status, plain.status);
    assert_eq!(graph.stdout, plain.stdout);
    let bytes = fs::read_to_string(p.0.path().join("project/out.json")).unwrap();
    for forbidden in [
        "secret-marker",
        "pw-marker",
        "PRIVATE_TOKEN",
        "echo public-output",
    ] {
        assert!(!bytes.contains(forbidden), "{forbidden} in report");
    }
    let doc: Value = serde_json::from_str(&bytes).unwrap();
    assert_eq!(doc["version"], 1);
    assert_eq!(doc["status"], "failed");
    assert_eq!(task(&doc, "bad")["status"], "failed");
    let after = task(&doc, "after");
    assert_eq!(after["status"], "not_run");
    assert_eq!(
        after["args"],
        json!(["[redacted]", "https://[redacted]@example.org/"])
    );
    assert!(edges(&doc).iter().any(|e| e["from"] == after["id"]
        && e["kind"] == "depends"
        && e["to"] == task(&doc, "bad")["id"]));
}

fn reports(dir: &std::path::Path) -> Vec<Value> {
    fs::read_dir(dir)
        .unwrap()
        .map(|file| {
            let path = file.unwrap().path();
            assert_eq!(path.extension().unwrap(), "json");
            serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
        })
        .collect()
}

#[test]
fn concurrent_runs_publish_separate_reports_even_on_failure() {
    let p = Project::new("[tasks.ok]\nrun = 'true'\n[tasks.bad]\nrun = 'exit 7'");
    let dir = p.0.path().join("reports");
    let start = |task: &str| {
        p.graph()
            .arg("--report-dir")
            .arg(&dir)
            .arg(task)
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    };
    let ok = start("ok");
    let bad = start("bad");
    for (run, code) in [(ok, 0), (bad, 7)] {
        let output = run.wait_with_output().unwrap();
        assert_eq!(output.status.code(), Some(code), "{output:?}");
    }
    let docs = reports(&dir);
    assert_eq!(docs.len(), 2);
    let mut ids = HashSet::new();
    for (name, status) in [("ok", "passed"), ("bad", "failed")] {
        let doc = docs.iter().find(|d| d["status"] == status).unwrap();
        assert_eq!(task(doc, name)["status"], status);
        let id = doc["provenance"]["run_id"].as_str().unwrap();
        assert!(!id.is_empty() && ids.insert(id));
    }
}

#[test]
fn a_nested_process_links_back_without_overwriting_the_outer_file() {
    let p = Project::new(
        r#"
[tasks.outer]
run = '"$BIN" run inner'
[tasks.inner]
run = 'test -z "$MISE_TASK_REPORT_FILE"'
"#,
    );
    let dir = p.0.path().join("reports");
    let outer = p.report(
        p.graph()
            .env("BIN", env!("CARGO_BIN_EXE_mise"))
            .env("MISE_TASK_REPORT_DIR", &dir),
        &["outer"],
        0,
    );
    let parent = &outer["provenance"]["run_id"];
    let caller = task(&outer, "outer")["id"]
        .as_u64()
        .expect("missing outer task ID");
    let docs = reports(&dir);
    assert_eq!(docs.len(), 2);
    assert!(docs.contains(&outer));
    let inner = docs
        .iter()
        .find(|d| d["provenance"]["run_id"] != *parent)
        .unwrap();
    assert_eq!(task(inner, "inner")["status"], "passed");
    assert_eq!(
        inner["provenance"]["parent"],
        format!("{}:{caller}", parent.as_str().unwrap())
    );
}
