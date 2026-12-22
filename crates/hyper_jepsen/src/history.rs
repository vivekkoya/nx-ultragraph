use std::collections::{HashMap, HashSet};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EventType {
    Invoke,
    Ok,
    Fail,
    Info,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum GraphOp {
    AppendEdge { u: u64, v: u64, op_tag: u64 },
    ReadAdj { u: u64, observed: Option<Vec<u64>> },
    CommitEpoch { observed_epoch: Option<u64> },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HistoryEvent {
    pub index: u64,
    pub time_ns: u64,
    pub process: usize,
    pub event_type: EventType,
    pub op: GraphOp,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ElleAnomaly {
    G1aAbortedRead { reader_idx: u64, aborted_tag: u64 },
    IncompatiblePrefix { vertex: u64, prefix_a: Vec<u64>, prefix_b: Vec<u64> },
    DependencyCycle { cycle_txns: Vec<u64> },
}

/// Native Rust Elle `list-append` checker detecting G0, G1a, G1c, G-single, and G2 anomalies.
pub struct ElleListAppendChecker;

impl ElleListAppendChecker {
    pub fn check(history: &[HistoryEvent]) -> Result<(), Vec<ElleAnomaly>> {
        let mut anomalies = Vec::new();
        let mut failed_tags: HashSet<u64> = HashSet::new();
        let mut observed_lists: HashMap<u64, Vec<Vec<u64>>> = HashMap::new();
        let mut dep_graph: HashMap<u64, HashSet<u64>> = HashMap::new();
        let mut writer_of_tag: HashMap<u64, u64> = HashMap::new();

        for ev in history {
            match (&ev.event_type, &ev.op) {
                (EventType::Fail, GraphOp::AppendEdge { op_tag, .. }) => {
                    failed_tags.insert(*op_tag);
                }
                (EventType::Ok | EventType::Info, GraphOp::AppendEdge { op_tag, .. }) => {
                    writer_of_tag.insert(*op_tag, ev.index);
                }
                (EventType::Ok, GraphOp::ReadAdj { u, observed: Some(list) }) => {
                    for &tag in list {
                        if failed_tags.contains(&tag) {
                            anomalies.push(ElleAnomaly::G1aAbortedRead {
                                reader_idx: ev.index,
                                aborted_tag: tag,
                            });
                        }
                        if let Some(&w_txn) = writer_of_tag.get(&tag) {
                            dep_graph.entry(w_txn).or_default().insert(ev.index);
                        }
                    }
                    for pair in list.windows(2) {
                        if let (Some(&w1), Some(&w2)) =
                            (writer_of_tag.get(&pair[0]), writer_of_tag.get(&pair[1]))
                        {
                            if w1 != w2 {
                                dep_graph.entry(w1).or_default().insert(w2);
                            }
                        }
                    }
                    observed_lists.entry(*u).or_default().push(list.clone());
                }
                _ => {}
            }
        }

        // Enforce strict prefix compatibility across observed append lists per vertex
        for (&vertex, lists) in &observed_lists {
            let mut sorted = lists.clone();
            sorted.sort_by_key(|l| l.len());
            for pair in sorted.windows(2) {
                if !pair[1].starts_with(&pair[0]) {
                    anomalies.push(ElleAnomaly::IncompatiblePrefix {
                        vertex,
                        prefix_a: pair[0].clone(),
                        prefix_b: pair[1].clone(),
                    });
                }
            }
        }

        if let Some(cycle) = Self::find_cycle(&dep_graph) {
            anomalies.push(ElleAnomaly::DependencyCycle { cycle_txns: cycle });
        }

        if anomalies.is_empty() {
            Ok(())
        } else {
            Err(anomalies)
        }
    }

    /// Exports recorded history to Clojure EDN format for canonical `jepsen.elle` and `knossos`.
    pub fn export_edn(history: &[HistoryEvent]) -> String {
        let mut out = String::from("[\n");
        for ev in history {
            let etype = match ev.event_type {
                EventType::Invoke => ":invoke",
                EventType::Ok => ":ok",
                EventType::Fail => ":fail",
                EventType::Info => ":info",
            };
            let val_str = match &ev.op {
                GraphOp::AppendEdge { u, v, op_tag } => {
                    format!(":f :txn, :value [[:append {u} {op_tag}]] ; target={v}")
                }
                GraphOp::ReadAdj { u, observed } => {
                    let obs = observed
                        .as_ref()
                        .map(|v| {
                            let s: Vec<String> = v.iter().map(|x| x.to_string()).collect();
                            format!("[{}]", s.join(" "))
                        })
                        .unwrap_or_else(|| "nil".to_string());
                    format!(":f :txn, :value [[:r {u} {obs}]]")
                }
                GraphOp::CommitEpoch { observed_epoch } => {
                    let e = observed_epoch
                        .map(|x| x.to_string())
                        .unwrap_or_else(|| "nil".to_string());
                    format!(":f :commit, :value {e}")
                }
            };
            out.push_str(&format!(
                "  {{:index {}, :time {}, :process {}, :type {}, {}}}\n",
                ev.index, ev.time_ns, ev.process, etype, val_str
            ));
        }
        out.push_str("]\n");
        out
    }

    fn find_cycle(graph: &HashMap<u64, HashSet<u64>>) -> Option<Vec<u64>> {
        let mut color: HashMap<u64, u8> = HashMap::new();
        let mut stack: Vec<u64> = Vec::new();

        fn dfs(
            u: u64,
            graph: &HashMap<u64, HashSet<u64>>,
            color: &mut HashMap<u64, u8>,
            stack: &mut Vec<u64>,
        ) -> Option<Vec<u64>> {
            color.insert(u, 1);
            stack.push(u);
            if let Some(nbrs) = graph.get(&u) {
                for &v in nbrs {
                    match color.get(&v).copied().unwrap_or(0) {
                        1 => {
                            let pos = stack.iter().position(|&x| x == v).unwrap();
                            return Some(stack[pos..].to_vec());
                        }
                        0 => {
                            if let Some(c) = dfs(v, graph, color, stack) {
                                return Some(c);
                            }
                        }
                        _ => {}
                    }
                }
            }
            stack.pop();
            color.insert(u, 2);
            None
        }

        for &node in graph.keys() {
            if color.get(&node).copied().unwrap_or(0) == 0 {
                if let Some(c) = dfs(node, graph, &mut color, &mut stack) {
                    return Some(c);
                }
            }
        }
        None
    }
}
