use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use eyre::{Result, bail};

use crate::config::Config;
use crate::file;
use crate::task::Task;
use crate::task::matching::{
    GetMatchingExt, build_task_ref_map, match_task_refs_with_context, strip_extension,
};
use crate::task::task_dep::TaskDep;
use crate::task::task_load_context::{
    TaskLoadContext, expand_colon_task_syntax, is_workspace_project_task,
};

use super::{ProjectId, WorkspaceProject, WorkspaceProvenance, WorkspaceProvider};

/// Discovers workspace projects from the direct `depends` participants of a
/// named aggregate task (`--projects-from <TASK>`).
#[derive(Debug)]
pub struct TaskWorkspaceProvider {
    aggregate_selector: String,
    expanded_selector: String,
    tasks: BTreeMap<String, Task>,
}

struct ParticipantEntry<'a> {
    task: &'a Task,
    root: PathBuf,
    source: Option<PathBuf>,
}

impl TaskWorkspaceProvider {
    /// Loads resolved workspace tasks from `config` and prepares discovery from
    /// the named aggregate task `selector`.
    pub async fn from_config(config: &Arc<Config>, selector: &str) -> Result<Self> {
        if selector.trim().is_empty() {
            bail!("--projects-from cannot be empty");
        }
        let expanded_selector = expand_colon_task_syntax(selector, config)?;
        let all_tasks = config
            .tasks_with_context(Some(&TaskLoadContext::all()))
            .await?;
        let tasks = all_tasks
            .iter()
            .filter(|(_, task)| !task.global)
            .map(|(name, task)| (name.clone(), task.clone()))
            .collect();
        Ok(Self {
            aggregate_selector: selector.to_string(),
            expanded_selector,
            tasks,
        })
    }

    #[cfg(test)]
    pub(crate) fn from_tasks(
        aggregate_selector: impl Into<String>,
        expanded_selector: impl Into<String>,
        tasks: BTreeMap<String, Task>,
    ) -> Self {
        Self {
            aggregate_selector: aggregate_selector.into(),
            expanded_selector: expanded_selector.into(),
            tasks,
        }
    }

    fn resolve_aggregate<'a>(
        &'a self,
        workspace_refs: &BTreeMap<String, &'a Task>,
    ) -> Result<&'a Task> {
        let mut matched = unique_matched_tasks(workspace_refs, &self.expanded_selector)?;
        if matched.is_empty() && is_bare_task_selector(&self.aggregate_selector) {
            let root_selector = format!("//:{}", self.aggregate_selector);
            if root_selector != self.expanded_selector {
                matched = unique_matched_tasks(workspace_refs, &root_selector)?;
            }
        }
        match matched.len() {
            0 => bail!(
                "--projects-from task not found: {}",
                self.aggregate_selector
            ),
            1 => Ok(matched
                .into_values()
                .next()
                .expect("single aggregate task match")),
            _ => {
                let names = matched.keys().cloned().collect::<Vec<_>>().join(", ");
                bail!(
                    "--projects-from {:?} matched multiple tasks: {names}",
                    self.aggregate_selector
                );
            }
        }
    }
}

impl WorkspaceProvider for TaskWorkspaceProvider {
    fn id(&self) -> &str {
        "task"
    }

    fn discover(&self, workspace_root: &Path) -> Result<Vec<WorkspaceProject>> {
        let workspace_refs = build_task_ref_map(self.tasks.iter());
        let aggregate = self.resolve_aggregate(&workspace_refs)?;

        let mut participants = BTreeMap::<String, &Task>::new();
        for dep in &aggregate.depends {
            if aggregate.dep_is_unrendered(dep) {
                bail!(
                    "--projects-from aggregate {} has unrendered dependency {:?}",
                    aggregate.name,
                    format_dep_selector(dep)
                );
            }
            let mut matched_any = false;
            for matched in match_task_refs_with_context(&workspace_refs, dep, Some(aggregate))? {
                if matched.name == aggregate.name && matched.global == aggregate.global {
                    continue;
                }
                matched_any = true;
                participants.insert(matched.name.clone(), matched);
            }
            if !matched_any && !dep.optional {
                bail!(
                    "--projects-from aggregate {} dependency {:?} matched no tasks",
                    aggregate.name,
                    format_dep_selector(dep)
                );
            }
        }

        let canonical_workspace_root = file::desymlink_path(workspace_root);
        let mut entries = BTreeMap::<ProjectId, ParticipantEntry<'_>>::new();
        let mut ids_by_task_name = BTreeMap::<String, ProjectId>::new();

        for task in participants.values().copied() {
            let id = ProjectId::new(self.id(), task_local_name(task))?;
            let config_root = task.config_root.as_deref().ok_or_else(|| {
                eyre::eyre!(
                    "participating task {} from aggregate {:?} has no project root",
                    task.name,
                    aggregate.name
                )
            })?;
            let root = workspace_relative_path(
                workspace_root,
                &canonical_workspace_root,
                config_root,
            )
            .ok_or_else(|| {
                eyre::eyre!(
                    "participating task {} from aggregate {:?} has root {} outside workspace {}",
                    task.name,
                    aggregate.name,
                    config_root.display(),
                    workspace_root.display()
                )
            })?;
            let source = if task.config_source.as_os_str().is_empty() {
                None
            } else {
                workspace_relative_path(
                    workspace_root,
                    &canonical_workspace_root,
                    &task.config_source,
                )
                .or_else(|| Some(task.config_source.clone()))
            };

            if let Some(existing) = entries.get(&id) {
                bail!(
                    "duplicate task project ID {id:?} from aggregate {:?}: declared by {} ({}) and {} ({})",
                    aggregate.name,
                    existing.task.name,
                    display_source(existing.source.as_deref()),
                    task.name,
                    display_source(source.as_deref()),
                );
            }
            ids_by_task_name.insert(task.name.clone(), id.clone());
            entries.insert(id, ParticipantEntry { task, root, source });
        }

        let participant_refs = build_task_ref_map(participants.iter().map(|(k, v)| (k, *v)));
        let mut projects = Vec::with_capacity(entries.len());

        for (id, entry) in &entries {
            let provenance = WorkspaceProvenance {
                provider: Some(self.id().to_string()),
                source: entry.source.clone(),
            };
            let mut project = WorkspaceProject::new(id.clone(), entry.root.clone());
            project.provenance = provenance.clone();
            project
                .metadata
                .insert("task".to_string(), entry.task.name.clone());
            project
                .metadata
                .insert("aggregate".to_string(), aggregate.name.clone());
            if !entry.task.description.is_empty() {
                project
                    .metadata
                    .insert("description".to_string(), entry.task.description.clone());
            }

            for dep in &entry.task.depends {
                if entry.task.dep_is_unrendered(dep) {
                    bail!(
                        "project dependency {:?} of {} ({id}) cannot be resolved statically",
                        format_dep_selector(dep),
                        entry.task.name
                    );
                }
                let matched_by_id =
                    match_task_refs_with_context(&participant_refs, dep, Some(entry.task))?
                        .into_iter()
                        .filter_map(|matched| {
                            ids_by_task_name
                                .get(&matched.name)
                                .map(|dep_id| (dep_id.clone(), matched))
                        })
                        .collect::<BTreeMap<_, _>>();

                match matched_by_id.len() {
                    0 => {
                        if dep.optional {
                            continue;
                        }
                        let selector = format_dep_selector(dep);
                        let non_participants =
                            match_task_refs_with_context(&workspace_refs, dep, Some(entry.task))
                                .unwrap_or_default()
                                .into_iter()
                                .filter(|matched| !ids_by_task_name.contains_key(&matched.name))
                                .map(|matched| matched.name.as_str())
                                .collect::<BTreeSet<_>>();
                        if non_participants.is_empty() {
                            bail!(
                                "project dependency {selector:?} of {} ({id}) matched no participating project from aggregate {:?}",
                                entry.task.name,
                                aggregate.name,
                            );
                        } else {
                            let names = non_participants.into_iter().collect::<Vec<_>>().join(", ");
                            bail!(
                                "project dependency {selector:?} of {} ({id}) matched no participating project from aggregate {:?} (matched only non-participating task(s): {names})",
                                entry.task.name,
                                aggregate.name,
                            );
                        }
                    }
                    1 => {
                        let (dep_id, _) = matched_by_id
                            .into_iter()
                            .next()
                            .expect("single participating dependency match");
                        project.dependencies.insert(dep_id.clone());
                        project
                            .dependency_provenance
                            .insert(dep_id, provenance.clone());
                    }
                    _ => {
                        let selector = format_dep_selector(dep);
                        let candidates = matched_by_id
                            .iter()
                            .map(|(dep_id, task)| format!("{dep_id} ({})", task.name))
                            .collect::<Vec<_>>()
                            .join(", ");
                        bail!(
                            "project dependency {selector:?} of {} ({id}) matched multiple participating projects from aggregate {:?}: {candidates}",
                            entry.task.name,
                            aggregate.name,
                        );
                    }
                }
            }

            projects.push(project);
        }

        Ok(projects)
    }
}

fn unique_matched_tasks<'a>(
    tasks: &BTreeMap<String, &'a Task>,
    pattern: &str,
) -> Result<BTreeMap<String, &'a Task>> {
    let mut matched = BTreeMap::new();
    for task in tasks.get_matching(pattern)? {
        matched.insert(task.name.clone(), *task);
    }
    Ok(matched)
}

fn is_bare_task_selector(selector: &str) -> bool {
    !selector.starts_with("//")
        && !selector.starts_with(':')
        && !selector.contains('/')
        && !is_workspace_project_task(selector)
}

fn task_local_name(task: &Task) -> &str {
    let local = task
        .name
        .strip_prefix("//")
        .and_then(|stripped| stripped.split_once(':').map(|(_, name)| name))
        .unwrap_or(&task.name);
    if task.name_from_file {
        strip_extension(local)
    } else {
        local
    }
}

fn workspace_relative_path(
    workspace_root: &Path,
    canonical_workspace_root: &Path,
    path: &Path,
) -> Option<PathBuf> {
    if let Ok(relative) = path.strip_prefix(workspace_root) {
        return Some(normalize_relative_path(relative));
    }
    let canonical = file::desymlink_path(path);
    canonical
        .strip_prefix(canonical_workspace_root)
        .ok()
        .map(normalize_relative_path)
}

fn normalize_relative_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(part) => normalized.push(part),
            Component::ParentDir => {
                normalized.pop();
            }
            Component::RootDir | Component::Prefix(_) => {}
        }
    }
    if normalized.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        normalized
    }
}

fn format_dep_selector(dep: &TaskDep) -> String {
    if dep.tags.is_empty() {
        dep.task.clone()
    } else if dep.task.is_empty() {
        format!("tag={}", dep.tags.join(","))
    } else {
        format!("{} (tag={})", dep.task, dep.tags.join(","))
    }
}

fn display_source(source: Option<&Path>) -> String {
    source
        .map(|path| path.display().to_string())
        .unwrap_or_else(|| "<unknown>".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::task::workspace::WorkspaceProjectGraph;
    use pretty_assertions::assert_eq;

    fn make_task(
        workspace_root: &Path,
        dir: &str,
        local_name: &str,
        tags: &[&str],
        depends: Vec<TaskDep>,
    ) -> (String, Task) {
        let (full_name, config_root, config_source) = if dir == "." {
            (
                format!("//:{local_name}"),
                workspace_root.to_path_buf(),
                workspace_root.join("mise.toml"),
            )
        } else {
            (
                format!("//{dir}:{local_name}"),
                workspace_root.join(dir),
                workspace_root.join(dir).join("mise.toml"),
            )
        };
        let task = Task {
            name: full_name.clone(),
            display_name: full_name.clone(),
            tags: tags.iter().map(|t| (*t).to_string()).collect(),
            config_root: Some(config_root),
            config_source,
            depends,
            ..Default::default()
        };
        (full_name, task)
    }

    fn tagged_dep(task: &str, tags: &[&str]) -> TaskDep {
        TaskDep {
            task: task.to_string(),
            args: Vec::new(),
            env: Default::default(),
            optional: false,
            tags: tags.iter().map(|t| (*t).to_string()).collect(),
        }
    }

    fn base_workspace_tasks(workspace_root: &Path) -> BTreeMap<String, Task> {
        let mut tasks = BTreeMap::new();
        for (name, task) in [
            make_task(
                workspace_root,
                ".",
                "units",
                &[],
                vec![tagged_dep("//...:*", &["component", "part"])],
            ),
            make_task(workspace_root, "editor", "editor", &["component"], vec![]),
            make_task(workspace_root, "alt", "editor_alt", &["component"], vec![]),
            make_task(
                workspace_root,
                "extensions",
                "extensions",
                &["part"],
                vec![],
            ),
            make_task(workspace_root, "other", "other", &["component"], vec![]),
            // Untagged ordinary namesake: not a direct participant of `units`.
            make_task(workspace_root, "other", "editor", &[], vec![]),
        ] {
            tasks.insert(name, task);
        }
        tasks
    }

    #[test]
    fn discovers_direct_participants_edges_and_provenance() {
        let root = Path::new("/workspace");
        let mut tasks = base_workspace_tasks(root);
        tasks
            .get_mut("//extensions:extensions")
            .unwrap()
            .depends
            .push("//...:editor".parse().unwrap());

        let provider = TaskWorkspaceProvider::from_tasks("units", "//:units", tasks);
        let graph = WorkspaceProjectGraph::discover(&provider, root).unwrap();

        let ids: Vec<&str> = graph.projects().map(|p| p.id.as_str()).collect();
        assert_eq!(
            ids,
            vec![
                "task:editor",
                "task:editor_alt",
                "task:extensions",
                "task:other",
            ]
        );

        let editor = graph.get(&"task:editor".parse().unwrap()).unwrap();
        assert_eq!(editor.root, Path::new("editor"));
        assert_eq!(editor.provenance.provider.as_deref(), Some("task"));
        assert_eq!(
            editor.provenance.source.as_deref(),
            Some(Path::new("editor/mise.toml"))
        );

        let extensions = graph.get(&"task:extensions".parse().unwrap()).unwrap();
        assert_eq!(extensions.root, Path::new("extensions"));
        let editor_id: ProjectId = "task:editor".parse().unwrap();
        assert_eq!(extensions.dependencies, BTreeSet::from([editor_id.clone()]));
        assert_eq!(
            extensions.dependency_provenance.get(&editor_id),
            Some(&WorkspaceProvenance {
                provider: Some("task".to_string()),
                source: Some(PathBuf::from("extensions/mise.toml")),
            })
        );
    }

    #[test]
    fn rejects_dependency_matching_only_non_participating_namesake() {
        let root = Path::new("/workspace");
        let mut tasks = base_workspace_tasks(root);
        tasks.remove("//editor:editor");
        tasks
            .get_mut("//extensions:extensions")
            .unwrap()
            .depends
            .push("//...:editor".parse().unwrap());

        let provider = TaskWorkspaceProvider::from_tasks("units", "//:units", tasks);
        let err = WorkspaceProjectGraph::discover(&provider, root).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("//...:editor"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("non-participating"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("//other:editor"),
            "unexpected error: {message}"
        );
    }

    #[test]
    fn rejects_ambiguous_participant_dependency() {
        let root = Path::new("/workspace");
        let mut tasks = base_workspace_tasks(root);
        tasks
            .get_mut("//extensions:extensions")
            .unwrap()
            .depends
            .push("//...:editor*".parse().unwrap());

        let provider = TaskWorkspaceProvider::from_tasks("units", "//:units", tasks);
        let err = WorkspaceProjectGraph::discover(&provider, root).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("//...:editor*"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("multiple participating projects"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("task:editor"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("task:editor_alt"),
            "unexpected error: {message}"
        );
    }

    #[test]
    fn rejects_duplicate_participant_project_ids() {
        let root = Path::new("/workspace");
        let mut tasks = base_workspace_tasks(root);
        let (name, dup) = make_task(root, "second", "editor", &["component"], vec![]);
        tasks.insert(name, dup);

        let provider = TaskWorkspaceProvider::from_tasks("units", "//:units", tasks);
        let err = WorkspaceProjectGraph::discover(&provider, root).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("duplicate task project ID"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("task:editor"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("//editor:editor"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("//second:editor"),
            "unexpected error: {message}"
        );
    }

    #[test]
    fn bare_aggregate_selector_falls_back_to_monorepo_root_from_subdir() {
        let root = Path::new("/workspace");
        let tasks = base_workspace_tasks(root);
        let provider = TaskWorkspaceProvider::from_tasks("units", "//editor:units", tasks);
        let graph = WorkspaceProjectGraph::discover(&provider, root).unwrap();
        assert_eq!(graph.projects().len(), 4);
    }

    #[test]
    fn missing_aggregate_selector_errors_clearly() {
        let root = Path::new("/workspace");
        let tasks = base_workspace_tasks(root);
        let provider = TaskWorkspaceProvider::from_tasks("missing", "//:missing", tasks);
        let err = WorkspaceProjectGraph::discover(&provider, root).unwrap_err();
        assert!(
            err.to_string().contains("missing"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn optional_dependency_allows_zero_but_still_rejects_ambiguous() {
        let root = Path::new("/workspace");
        let mut tasks = base_workspace_tasks(root);
        tasks
            .get_mut("//extensions:extensions")
            .unwrap()
            .depends
            .push(TaskDep {
                task: "//...:absent".to_string(),
                args: Vec::new(),
                env: Default::default(),
                optional: true,
                tags: Vec::new(),
            });

        let provider = TaskWorkspaceProvider::from_tasks("units", "//:units", tasks.clone());
        let graph = WorkspaceProjectGraph::discover(&provider, root).unwrap();
        let extensions = graph.get(&"task:extensions".parse().unwrap()).unwrap();
        assert!(extensions.dependencies.is_empty());

        tasks
            .get_mut("//extensions:extensions")
            .unwrap()
            .depends
            .push(TaskDep {
                task: "//...:editor*".to_string(),
                args: Vec::new(),
                env: Default::default(),
                optional: true,
                tags: Vec::new(),
            });
        let provider = TaskWorkspaceProvider::from_tasks("units", "//:units", tasks);
        let err = WorkspaceProjectGraph::discover(&provider, root).unwrap_err();
        assert!(
            err.to_string().contains("//...:editor*"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn detects_dependency_cycles_between_task_projects() {
        let root = Path::new("/workspace");
        let mut tasks = base_workspace_tasks(root);
        tasks
            .get_mut("//editor:editor")
            .unwrap()
            .depends
            .push("//...:extensions".parse().unwrap());
        tasks
            .get_mut("//extensions:extensions")
            .unwrap()
            .depends
            .push("//...:editor".parse().unwrap());

        let provider = TaskWorkspaceProvider::from_tasks("units", "//:units", tasks);
        let err = WorkspaceProjectGraph::discover(&provider, root).unwrap_err();
        assert!(err.to_string().contains("cycle"), "unexpected error: {err}");
    }

    #[test]
    fn strips_script_extension_for_file_task_project_id() {
        let root = Path::new("/workspace");
        let mut tasks = BTreeMap::new();
        let (units_name, units) = make_task(
            root,
            ".",
            "units",
            &[],
            vec![tagged_dep("//...:*", &["component"])],
        );
        let (script_name, mut script) =
            make_task(root, "editor", "editor.sh", &["component"], vec![]);
        script.name_from_file = true;
        tasks.insert(units_name, units);
        tasks.insert(script_name, script);

        let provider = TaskWorkspaceProvider::from_tasks("units", "//:units", tasks);
        let graph = WorkspaceProjectGraph::discover(&provider, root).unwrap();
        assert!(graph.get(&"task:editor".parse().unwrap()).is_some());
    }

    #[test]
    fn affected_selection_tracks_edge_addition_and_removal() {
        use crate::task::workspace::AffectedProjectReason;

        let root = Path::new("/workspace");
        let mut tasks = base_workspace_tasks(root);
        let editor_id: ProjectId = "task:editor".parse().unwrap();
        let extensions_id: ProjectId = "task:extensions".parse().unwrap();

        let graph = WorkspaceProjectGraph::discover(
            &TaskWorkspaceProvider::from_tasks("units", "//:units", tasks.clone()),
            root,
        )
        .unwrap();
        let affected = graph
            .affected_projects_for_changes(
                root,
                [Path::new("editor/settings")],
                &[],
                &BTreeMap::new(),
                &BTreeMap::new(),
                &BTreeMap::new(),
            )
            .unwrap();
        assert_eq!(
            affected
                .projects()
                .map(|(id, _)| id.clone())
                .collect::<Vec<_>>(),
            vec![editor_id.clone()]
        );

        tasks
            .get_mut("//extensions:extensions")
            .unwrap()
            .depends
            .push("//...:editor".parse().unwrap());
        let graph = WorkspaceProjectGraph::discover(
            &TaskWorkspaceProvider::from_tasks("units", "//:units", tasks.clone()),
            root,
        )
        .unwrap();
        let affected = graph
            .affected_projects_for_changes(
                root,
                [Path::new("editor/settings")],
                &[],
                &BTreeMap::new(),
                &BTreeMap::new(),
                &BTreeMap::new(),
            )
            .unwrap();
        assert_eq!(
            affected
                .projects()
                .map(|(id, _)| id.clone())
                .collect::<Vec<_>>(),
            vec![editor_id.clone(), extensions_id.clone()]
        );
        let extensions_reasons = affected
            .projects()
            .find(|(id, _)| **id == extensions_id)
            .unwrap()
            .1;
        assert!(
            extensions_reasons.contains(&AffectedProjectReason::Dependent {
                dependency: editor_id.clone(),
            })
        );

        tasks
            .get_mut("//extensions:extensions")
            .unwrap()
            .depends
            .clear();
        let graph = WorkspaceProjectGraph::discover(
            &TaskWorkspaceProvider::from_tasks("units", "//:units", tasks),
            root,
        )
        .unwrap();
        let affected = graph
            .affected_projects_for_changes(
                root,
                [Path::new("editor/settings")],
                &[],
                &BTreeMap::new(),
                &BTreeMap::new(),
                &BTreeMap::new(),
            )
            .unwrap();
        assert_eq!(
            affected
                .projects()
                .map(|(id, _)| id.clone())
                .collect::<Vec<_>>(),
            vec![editor_id]
        );
    }

    #[test]
    fn rejects_ambiguous_aggregate_selector() {
        let root = Path::new("/workspace");
        let mut tasks = base_workspace_tasks(root);
        let (extra_name, extra_units) = make_task(
            root,
            "alt",
            "units",
            &[],
            vec![tagged_dep("//...:*", &["component"])],
        );
        tasks.insert(extra_name, extra_units);

        let provider = TaskWorkspaceProvider::from_tasks("//...:units", "//...:units", tasks);
        let err = WorkspaceProjectGraph::discover(&provider, root).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("matched multiple tasks"),
            "unexpected error: {message}"
        );
        assert!(message.contains("//:units"), "unexpected error: {message}");
        assert!(
            message.contains("//alt:units"),
            "unexpected error: {message}"
        );
    }

    #[test]
    fn rejects_dependency_matching_no_tasks_at_all() {
        let root = Path::new("/workspace");
        let mut tasks = base_workspace_tasks(root);
        tasks
            .get_mut("//extensions:extensions")
            .unwrap()
            .depends
            .push("//...:nonexistent".parse().unwrap());

        let provider = TaskWorkspaceProvider::from_tasks("units", "//:units", tasks);
        let err = WorkspaceProjectGraph::discover(&provider, root).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("//...:nonexistent"),
            "unexpected error: {message}"
        );
        assert!(
            !message.contains("non-participating"),
            "unexpected error: {message}"
        );
    }
}
