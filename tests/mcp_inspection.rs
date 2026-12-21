//! Exercise the public inspection protocol against the same binary and project as the CLI.

use std::fs;
use std::path::PathBuf;
use std::process::{Output, Stdio};
use std::time::Duration;

use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdout, Command};
use tokio::time::timeout;

const LIMIT: Duration = Duration::from_secs(30);

struct Project {
    root: TempDir,
    dir: PathBuf,
    experimental: bool,
    trusted: bool,
}

impl Project {
    fn new(config: &str) -> Self {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().canonicalize().unwrap().join("project");
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("mise.toml"), config).unwrap();
        Self {
            root,
            dir,
            experimental: true,
            trusted: true,
        }
    }

    fn command(&self) -> Command {
        let root = self.root.path().canonicalize().unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_mise"));
        cmd.current_dir(&self.dir)
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap())
            .env("HOME", root.join("home"))
            .env("MISE_CEILING_PATHS", &root)
            .env(
                "MISE_EXPERIMENTAL",
                if self.experimental { "1" } else { "0" },
            )
            .env("MISE_HISTORY_NOTIFY", "0")
            .env("MISE_OFFLINE", "1")
            .env("MISE_YES", "0")
            .stdin(Stdio::null())
            .kill_on_drop(true);
        for name in ["CONFIG", "SYSTEM", "CACHE", "DATA", "STATE"] {
            cmd.env(format!("MISE_{name}_DIR"), root.join(name));
        }
        if self.trusted {
            cmd.env("MISE_TRUSTED_CONFIG_PATHS", root);
        }
        cmd
    }

    async fn output(&self, args: &[&str]) -> Output {
        timeout(LIMIT, self.command().args(args).output())
            .await
            .unwrap_or_else(|_| panic!("mise {args:?} timed out"))
            .unwrap()
    }

    async fn cli(&self, args: &[&str]) -> String {
        let out = self.output(args).await;
        assert!(
            out.status.success(),
            "mise {args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    }

    async fn json(&self, args: &[&str]) -> Value {
        serde_json::from_str(&self.cli(args).await).unwrap()
    }

    async fn mcp(&self) -> Session {
        let mut child = self
            .command()
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let lines = BufReader::new(child.stdout.take().unwrap()).lines();
        let mut session = Session {
            child,
            lines,
            id: 0,
        };
        let hello = session
            .request(
                "initialize",
                json!({
                    "protocolVersion":"2025-03-26", "capabilities":{},
                    "clientInfo":{"name":"mise-test","version":"1"}
                }),
            )
            .await;
        assert!(
            hello["result"]["capabilities"]["resources"].is_object(),
            "{hello}"
        );
        session
            .send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}))
            .await;
        session
    }
}

struct Session {
    child: Child,
    lines: Lines<BufReader<ChildStdout>>,
    id: u64,
}

impl Session {
    async fn send(&mut self, message: Value) {
        let input = self.child.stdin.as_mut().unwrap();
        input
            .write_all(format!("{message}\n").as_bytes())
            .await
            .unwrap();
        input.flush().await.unwrap();
    }

    async fn request(&mut self, method: &str, params: Value) -> Value {
        self.id += 1;
        timeout(LIMIT, async {
            self.send(json!({"jsonrpc":"2.0","id":self.id,"method":method,"params":params}))
                .await;
            loop {
                let line = self
                    .lines
                    .next_line()
                    .await
                    .unwrap()
                    .expect("MCP server exited");
                let msg: Value = serde_json::from_str(&line).unwrap();
                if msg.get("id").is_some() {
                    assert_eq!(msg["id"], self.id);
                    return msg;
                }
            }
        })
        .await
        .unwrap_or_else(|_| panic!("MCP {method} timed out"))
    }

    async fn read(&mut self, uri: &str) -> Value {
        self.request("resources/read", json!({"uri":uri})).await
    }

    async fn text(&mut self, uri: &str) -> String {
        let msg = self.read(uri).await;
        assert!(msg.get("error").is_none(), "{uri}: {}", msg["error"]);
        let items = msg["result"]["contents"]
            .as_array()
            .expect("resource contents");
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["uri"], uri);
        items[0]["text"].as_str().expect("text resource").to_owned()
    }

    async fn json(&mut self, uri: &str) -> Value {
        serde_json::from_str(&self.text(uri).await).unwrap()
    }
}

#[tokio::test]
async fn existing_resources_still_describe_the_project() {
    let p = Project::new("[env]\nSAMPLE = 'ok'\n[tasks.build]\nrun = 'echo ran > ran'");
    let mut mcp = p.mcp().await;
    assert_eq!(
        mcp.json("mise://config").await["project_root"],
        json!(p.dir)
    );
    assert_eq!(mcp.json("mise://env").await["SAMPLE"], "ok");
    assert_eq!(mcp.json("mise://tasks").await[0]["name"], "build");
    assert!(mcp.json("mise://tools").await.is_object());
    assert!(!p.dir.join("ran").exists());
}

#[tokio::test]
async fn discovery_does_not_evaluate_project_templates() {
    let p = Project::new(
        r#"[env]
VALUE = "{{ exec(command='echo ran > evaluated') }}"
"#,
    );
    let mut mcp = p.mcp().await;
    let resources = mcp.request("resources/list", json!({})).await;
    let templates = mcp.request("resources/templates/list", json!({})).await;
    assert!(!p.dir.join("evaluated").exists());
    // Prove the same project actually evaluates the template when asked for its environment.
    p.cli(&["env", "--json"]).await;
    assert!(p.dir.join("evaluated").exists());
    let list = resources["result"]["resources"].as_array().unwrap();
    for name in [
        "tools",
        "env",
        "tasks",
        "config",
        "watch",
        "settings",
        "history",
        "usage",
        "env-sources",
    ] {
        let uri = format!("mise://{name}");
        assert!(list.iter().any(|r| r["uri"] == uri), "missing {uri}");
    }
    let list = templates["result"]["resourceTemplates"].as_array().unwrap();
    for uri in ["mise://task{?name}", "mise://plan{?name,args*}"] {
        assert!(
            list.iter().any(|r| r["uriTemplate"] == uri),
            "missing {uri}"
        );
    }
}

#[tokio::test]
async fn task_reads_match_cli_for_the_exact_project_without_running_any_task() {
    let p = Project::new(
        r#"
monorepo_root = true
[monorepo]
config_roots = ["web"]
[task_templates.base]
tags = ["inherited"]
[tasks.lint]
usage = 'flag "--fix"'
run = "echo lint > ran"
[tasks.build]
extends = "base"
depends = ["//:lint --fix", "//:lint"]
usage = 'arg "<target>"'
run = "echo root > ran"
"#,
    );
    fs::write(
        p.dir.join("mise.local.toml"),
        "[tasks.build]\ndescription = 'Local build'",
    )
    .unwrap();
    let web = p.dir.join("web");
    fs::create_dir(&web).unwrap();
    fs::write(
        web.join("mise.toml"),
        "[tasks.build]\nrun = 'echo web > ran'",
    )
    .unwrap();
    let root = p.json(&["tasks", "info", "--json", "//:build"]).await;
    let child = p.json(&["tasks", "info", "--json", "//web:build"]).await;
    assert_eq!(root["depends"], json!([["//:lint", "--fix"], "//:lint"]));
    assert_eq!(root["tags"], json!(["inherited"]));
    assert_eq!(root["config_sources"].as_array().unwrap().len(), 2);
    assert_eq!(
        root["usage_spec"]["cmd"]["args"].as_array().unwrap().len(),
        1
    );
    let mut mcp = p.mcp().await;
    assert_eq!(mcp.json("mise://task?name=%2F%2Fweb%3Abuild").await, child);
    assert_eq!(mcp.json("mise://task?name=%2F%2F%3Abuild").await, root);
    assert!(!web.join("ran").exists() && !p.dir.join("ran").exists());
}

#[tokio::test]
async fn task_names_are_exact_and_required_once() {
    let p = Project::new("[tasks.build]\nalias = ['b']\nrun = 'echo build'");
    let mut mcp = p.mcp().await;
    assert_eq!(mcp.json("mise://task?name=build").await["name"], "build");
    for name in ["b", "b%2A", "missing"] {
        let reply = mcp.read(&format!("mise://task?name={name}")).await;
        assert_eq!(
            reply["error"]["code"], -32002,
            "expected ResourceNotFound for {name}"
        );
    }
    for uri in [
        "mise://task",
        "mise://task?name=",
        "mise://task?name=build&name=build",
    ] {
        assert_eq!(
            mcp.read(uri).await["error"]["code"],
            -32602,
            "expected InvalidParams for {uri}"
        );
    }
}

#[tokio::test]
async fn plan_preserves_arguments_dependencies_files_and_unresolved_expressions() {
    let p = Project::new(
        r#"
[tasks.build]
usage = '''
arg "<first>"
arg "<second>"
'''
depends = [{ task = "prepare", args = ["{{usage.first}}"] }]
sources = ["*.txt"]
run = ["echo build > ran", { task = "{{ exec(command='echo dynamic > ran; echo prepare') }}" }]
[tasks.prepare]
usage = 'arg "<label>"'
run = "echo prepare > ran"
"#,
    );
    fs::write(p.dir.join("input.txt"), "data").unwrap();
    let expected = p
        .json(&["tasks", "plan", "--json", "build", "a b", ""])
        .await;
    let call = &expected["tasks"][expected["roots"][0].as_u64().unwrap() as usize];
    assert_eq!(call["args"], json!(["a b", ""]));
    assert_eq!(call["sources"]["files"], json!(["input.txt"]));
    assert!(!call["unresolved"].as_array().unwrap().is_empty());
    assert!(!expected["edges"].as_array().unwrap().is_empty());
    assert!(!p.dir.join("ran").exists(), "CLI planning ran a command");
    let actual = p
        .mcp()
        .await
        .json("mise://plan?name=build&args=a%20b&args=")
        .await;
    assert_eq!(actual, expected);
    assert!(!p.dir.join("ran").exists());
}

#[tokio::test]
async fn plan_respects_the_experimental_setting() {
    let mut p = Project::new("[tasks.build]\nrun = 'echo build > ran'");
    p.experimental = false;
    let out = p.output(&["tasks", "plan", "--json", "build"]).await;
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("experimental"));
    let reply = p.mcp().await.read("mise://plan?name=build").await;
    assert!(
        reply["error"]["message"]
            .as_str()
            .unwrap()
            .contains("experimental"),
        "{reply}"
    );
    assert!(!p.dir.join("ran").exists());
}

#[tokio::test]
async fn history_exposes_summaries_without_run_arguments() {
    let p = Project::new("[tasks.build]\nrun = 'echo built'\n[tasks.fail]\nrun = 'exit 2'");
    p.cli(&["run", "build", "private-argument"]).await;
    assert!(!p.output(&["run", "fail"]).await.status.success());
    assert!(
        p.cli(&["tasks", "history", "--json"])
            .await
            .contains("private-argument")
    );
    let expected = p.json(&["tasks", "history", "--summary", "--json"]).await;
    assert_eq!(expected.as_array().unwrap().len(), 2);
    assert!(!expected.to_string().contains("private-argument"));
    assert_eq!(p.mcp().await.json("mise://history").await, expected);
}

#[tokio::test]
async fn watch_preserves_roots_and_globs_even_without_matches() {
    let p = Project::new(
        r#"
[env]
_.file = ".env"
[[watch_files]]
patterns = ["*.txt", "missing/*.cfg"]
run = "echo watch > ran"
"#,
    );
    fs::write(p.dir.join("input.txt"), "data").unwrap();
    fs::write(p.dir.join("mise.lock"), "").unwrap();
    fs::write(p.dir.join(".env"), "WATCHED=yes").unwrap();
    assert_eq!(p.json(&["env", "--json"]).await["WATCHED"], "yes");
    let watch = p.mcp().await.json("mise://watch").await;
    let entries = watch["watch_files"].as_array().unwrap();
    for file in ["mise.toml", "mise.lock", ".env"] {
        assert!(
            entries.contains(&json!({"root":null,"patterns":[p.dir.join(file)]})),
            "{watch}"
        );
    }
    assert!(
        entries.contains(&json!({"root":p.dir,"patterns":["*.txt","missing/*.cfg"]})),
        "{watch}"
    );
    assert!(!watch.to_string().contains("input.txt"));
    assert!(!p.dir.join("ran").exists());
}

#[tokio::test]
async fn env_sources_reports_only_winning_paths_and_refreshes_in_a_new_session() {
    let mut p = Project::new("[env]\nBASE = 'parent'\nSHARED = 'old'\n_.file = '.env'");
    fs::write(p.dir.join(".env"), "EXTRA=from-file").unwrap();
    let parent = p.dir.clone();
    p.dir.push("sub");
    fs::create_dir(&p.dir).unwrap();
    let child = p.dir.join("mise.toml");
    fs::write(&child, "[env]\nSHARED = 'private-value'").unwrap();

    let cli = p.json(&["env", "--json-extended"]).await;
    assert_eq!(cli["SHARED"]["value"], "private-value");
    let expected =
        json!({"BASE":parent.join("mise.toml"),"EXTRA":parent.join(".env"),"SHARED":child});
    for (name, path) in expected.as_object().unwrap() {
        assert_eq!(&cli[name]["source"], path);
    }
    assert_eq!(p.mcp().await.json("mise://env-sources").await, expected);
    fs::write(child, "[env]\nOTHER = 'new'").unwrap();
    let fresh = p.mcp().await.json("mise://env-sources").await;
    assert_eq!(fresh["SHARED"], json!(parent.join("mise.toml")));
}

#[tokio::test]
async fn settings_include_provenance_and_follow_cli_visibility() {
    let p = Project::new("[settings]\njobs = 6\n[settings.status]\nshow_env = true");
    let expected = p
        .json(&["settings", "ls", "--all", "--json-extended"])
        .await;
    assert_eq!(expected["jobs"]["value"], 6);
    assert_eq!(expected["jobs"]["source"], json!(p.dir.join("mise.toml")));
    assert_eq!(p.mcp().await.json("mise://settings").await, expected);
}

#[tokio::test]
async fn usage_includes_the_minimum_version_and_completion_metadata() {
    let p = Project::new("");
    let expected = p.cli(&["usage"]).await;
    assert!(expected.starts_with("min_usage_version "));
    assert!(expected.contains("complete installed_tool"));
    let actual = p.mcp().await.text("mise://usage").await;
    // Keep a full spec (hundreds of kilobytes) out of failure output.
    assert!(
        actual.lines().eq(expected.lines()),
        "resource differs from mise usage"
    );
}

#[tokio::test]
async fn untrusted_project_cannot_run_templates_during_inspection() {
    let mut p = Project::new(
        r#"
[env]
PROBE = "{{ exec(command='echo ran > ran') }}"
[tasks.build]
run = "echo build > ran"
"#,
    );
    p.trusted = false;
    let mut mcp = p.mcp().await;
    for uri in [
        "mise://env",
        "mise://task?name=build",
        "mise://plan?name=build",
        "mise://env-sources",
        "mise://watch",
        "mise://history",
    ] {
        let reply = mcp.read(uri).await;
        assert!(
            reply["error"]["message"]
                .as_str()
                .is_some_and(|s| s.contains("trust")),
            "{uri}: {reply}"
        );
        assert!(!p.dir.join("ran").exists());
    }
    assert!(p.cli(&["trust", "--show"]).await.contains("untrusted"));
}
