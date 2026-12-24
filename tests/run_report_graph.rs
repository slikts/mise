//! Graph detail for `mise run` reports
//!
//! `MISE_TASK_REPORT_DETAIL=graph mise run --report-file run.json verify`
//! keeps the v1 fields and adds `provenance.run_id`, `provenance.edges` and
//! an integer `id` on each scheduled task. Identify an occurrence by (run_id, id).
//! Retries stay on one occurrence. Two parents can call the same task separately.
//!
//! Edges point from the declaring occurrence to its target, including for
//! `depends_post`. A task's `provenance.parent` is the ID of the caller that
//! introduced its nested graph, or null in the top-level graph. If A runs B
//! and B depends on C, both B and C have parent A. The edges are A → B
//! (`run`) and B → C (`depends`).
//!
//! A `completed_earlier` edge points to the occurrence reused by this caller.
//! Other callers' results do not make that target ambiguous. Only if the
//! execution itself cannot distinguish targets may `to` be null with `to_task`
//! naming the task.
//!
//! Task provenance includes effective `tags`, the defining file (`config_source`)
//! and the resolved working directory (`dir`, null if unknown). Graph reports
//! redact registered secrets in names, paths and tags as well as arguments.
//! `cache.restored` is true only for a restore. `cache.cache_key` identifies
//! the lookup when available. Equal keys can yield different output bytes.
//!
//! `--report-dir DIR` (or `MISE_TASK_REPORT_DIR`) publishes one complete JSON file
//! per run. Readers must never see a partial JSON document. Nested processes
//! inherit the directory from either form. The explicit report file stays
//! private to its run. Directory reports default to plain v1. With graph
//! detail, a nested report names its caller in the document's
//! `provenance.parent` as `<run_id>:<id>`.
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

// None of these fixtures is a matrix task, so the optional matrix key is absent.
fn assert_v1_fields(doc: &Value, plain: bool) {
    let check = |value: &Value, fields: &[&str]| {
        let object = value.as_object().unwrap();
        for field in fields {
            assert!(object.contains_key(*field), "missing {field} in {value}");
        }
        if plain {
            assert_eq!(object.len(), fields.len(), "unexpected v1 field in {value}");
        }
    };
    assert_eq!(doc["version"], 1);
    check(
        doc,
        &[
            "version",
            "status",
            "started_at",
            "ended_at",
            "duration_ms",
            "tasks",
        ],
    );
    for t in tasks(doc) {
        check(
            t,
            &[
                "name",
                "args",
                "status",
                "exit_code",
                "duration_ms",
                "started_at",
                "ended_at",
                "lock_wait_ms",
                "attempts",
            ],
        );
    }
}

#[test]
fn plain_report_keeps_the_v1_format_on_failure() {
    let p = Project::new("[tasks.bad]\nrun = 'exit 7'");
    let doc = p.report(&mut p.run(), &["bad"], 7);
    assert_v1_fields(&doc, true);
    assert_eq!(tasks(&doc).len(), 1);
    assert_eq!(doc["status"], "failed");
    let task = &doc["tasks"][0];
    assert_eq!(task["name"], "bad");
    assert_eq!(task["exit_code"], 7);
    assert_eq!(task["attempts"], 1);
    assert_eq!(task["args"], json!([]));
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

fn target<'a>(doc: &'a Value, source: &Value, kind: &str, resolution: &str) -> &'a Value {
    let mut matching = edges(doc).iter().filter(|e| {
        e["from"] == source["id"] && e["kind"] == kind && e["resolution"] == resolution
    });
    let edge = matching
        .next()
        .unwrap_or_else(|| panic!("missing {kind} from {source}: {doc}"));
    assert!(
        matching.next().is_none(),
        "multiple {kind} edges from {source}"
    );
    let id = edge["to"]
        .as_u64()
        .unwrap_or_else(|| panic!("missing target for {edge}"));
    tasks(doc)
        .iter()
        .find(|t| t["id"] == id)
        .unwrap_or_else(|| panic!("dangling edge {edge}"))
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
    assert_v1_fields(&doc, false);
    assert_eq!(tasks(&doc).len(), 7);
    let ids: HashSet<_> = tasks(&doc)
        .iter()
        .map(|t| t["id"].as_u64().expect("missing occurrence ID"))
        .collect();
    assert_eq!(ids.len(), tasks(&doc).len());
    for (name, status, code) in [("first", "failed", 1), ("second", "passed", 0)] {
        let parent = task(&doc, name);
        assert_eq!(parent["provenance"].get("parent"), Some(&Value::Null));
        let leaf = target(&doc, parent, "run", "scheduled");
        let gate = target(&doc, leaf, "depends", "scheduled");
        assert_eq!(leaf["name"], "leaf");
        assert_eq!(gate["name"], "gate");
        assert_eq!(leaf["provenance"]["parent"], parent["id"]);
        assert_eq!(gate["provenance"]["parent"], parent["id"]);
        assert_eq!(leaf["status"], status, "leaf called by {name}");
        assert_eq!(leaf["exit_code"], code);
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
    let verify = task(&doc, "verify");
    assert_eq!(
        edges(&doc)
            .iter()
            .filter(|e| e["from"] == verify["id"])
            .count(),
        4
    );
    for (kind, name, resolution) in [
        ("depends", "setup", "scheduled"),
        ("wait_for", "peer", "scheduled"),
        ("depends_post", "cleanup", "scheduled"),
        ("run", "setup", "completed_earlier"),
    ] {
        assert_eq!(target(&doc, verify, kind, resolution), task(&doc, name));
    }
}

#[test]
fn b_reuses_its_own_leaf_even_when_a_ran_the_same_task() {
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
    let a = task(&doc, "a");
    let b = task(&doc, "b");
    let first = target(&doc, a, "run", "scheduled");
    let second = target(&doc, b, "run", "scheduled");
    assert_eq!(first["name"], "leaf");
    assert_eq!(second["name"], "leaf");
    assert_ne!(first["id"], second["id"]);
    assert_eq!(first["provenance"]["parent"], a["id"]);
    assert_eq!(second["provenance"]["parent"], b["id"]);
    assert_eq!(target(&doc, b, "run", "completed_earlier"), second);
}

#[test]
fn two_dependents_share_one_prerequisite_even_when_it_retries() {
    let p = Project::new(
        r#"
[settings]
experimental = true
[tasks.prepare]
retry = 1
run = 'echo attempt >> attempts; test "$(wc -l < attempts)" -eq 2'
[tasks.a]
depends = ["prepare"]
run = "true"
[tasks.b]
depends = ["prepare"]
run = "true"
[tasks.all]
depends = ["a", "b"]
"#,
    );
    let doc = p.report(&mut p.graph(), &["all"], 0);
    let prepare = task(&doc, "prepare");
    assert_eq!(prepare["attempts"], 2);
    assert_eq!(prepare["status"], "flaky");
    assert_eq!(
        fs::read_to_string(p.0.path().join("project/attempts")).unwrap(),
        "attempt\nattempt\n"
    );
    for name in ["a", "b"] {
        assert_eq!(
            target(&doc, task(&doc, name), "depends", "scheduled"),
            prepare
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
    assert_eq!(before["provenance"]["cache"]["restored"], false);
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
run = "echo public-output; echo public-error >&2; exit 7"
[tasks.after]
depends = ["bad"]
run = "exit 99"
"#,
    );
    let args = [
        "--quiet",
        "--output",
        "interleave",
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
    assert!(String::from_utf8_lossy(&plain.stdout).contains("public-output"));
    assert!(String::from_utf8_lossy(&plain.stderr).contains("public-error"));
    assert_eq!(graph.stdout, plain.stdout);
    assert_eq!(graph.stderr, plain.stderr);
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
    assert_v1_fields(&doc, false);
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

#[test]
fn registered_secrets_are_redacted_in_graph_metadata() {
    let p = Project::new(
        r#"
[env]
PRIVATE_TOKEN = {value = "private-marker", redact = true}
[tasks.check-private-marker]
tags = ["tag-private-marker"]
run = "true"
"#,
    );
    let project = p.0.path().join("dir-private-marker");
    fs::rename(p.0.path().join("project"), &project).unwrap();
    let doc = p.report(p.graph().current_dir(project), &["check-private-marker"], 0);
    let t = &tasks(&doc)[0];
    let ctx = &t["provenance"];
    assert_eq!(t["name"], "check-[redacted]");
    assert_eq!(ctx["tags"], json!(["tag-[redacted]"]));
    for key in ["config_source", "dir"] {
        assert!(ctx[key].as_str().unwrap().contains("dir-[redacted]"));
    }
    assert!(!doc.to_string().contains("private-marker"));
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
fn a_directory_alone_publishes_plain_v1_for_each_process() {
    let p = Project::new(
        r#"
[tasks.outer]
run = '"$BIN" run inner'
[tasks.inner]
run = "true"
"#,
    );
    let dir = p.0.path().join("reports");
    let output = p
        .run()
        .env("BIN", env!("CARGO_BIN_EXE_mise"))
        .env("MISE_TASK_REPORT_DIR", &dir)
        .arg("outer")
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let docs = reports(&dir);
    assert_eq!(docs.len(), 2);
    for doc in &docs {
        assert_v1_fields(doc, true);
        assert_eq!(tasks(doc).len(), 1);
    }
    for name in ["outer", "inner"] {
        assert!(docs.iter().any(|doc| tasks(doc)[0]["name"] == name));
    }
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
run = 'test -z "$MISE_TASK_REPORT_FILE" && "$BIN" run inner && test ! -e ../outer.json'
[tasks.inner]
run = 'test -z "$MISE_TASK_REPORT_FILE"'
"#,
    );
    let dir = p.0.path().join("reports");
    let file = p.0.path().join("outer.json");
    let output = p
        .graph()
        .env("BIN", env!("CARGO_BIN_EXE_mise"))
        .env("MISE_TASK_REPORT_FILE", &file)
        .arg("--report-dir")
        .arg(&dir)
        .arg("outer")
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let outer: Value = serde_json::from_slice(&fs::read(file).unwrap()).unwrap();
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
