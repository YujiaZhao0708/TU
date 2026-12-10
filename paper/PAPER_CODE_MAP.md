# TU paper–code map

Source: revision (25) of the supplied 28-page manuscript, *TransUniverse: A Unified Framework for Autonomous Search and Experimental Validation in Transportation Research*. Section, equation, figure and table numbers refer to that manuscript version, synchronized on 10 December 2026. See [synchronization notes](MANUSCRIPT_SYNC.md) for the source fingerprint and updated result coverage.

## Shared mechanism

| Manuscript | Concept | Selected TU code | Coverage |
|---|---|---|---|
| §3.1, Eq. (1) | Domain definition and parsing | [`SearchDomain`, `Parsed`](../TU/search/domain.py) | Shared protocol; execution facilities omitted |
| §3.1, Eq. (2) | Objective orientation and incumbent selection | [`FeatureAxes`, `Database`](../TU/search/database.py) | Minimize/maximize convention and archive selection |
| §3.3.1, Eq. (3) | Archive, history, processed keys, repair queue and budget | [`run_search`, `SearchRun`, `Broken`](../TU/search/loop.py) | Search state and bounded repair logic |
| §3.3.1, Eq. (4) | Draft / Improve / Debug | [`Context`, `DraftOp`, `ImproveOp`, `DebugOp`](../TU/search/operators.py) | Operator logic and proposal context; provider integrations omitted |
| §3.3.2 | Candidate identity and behavioral/semantic checks | [`screen`, `already_known`](../TU/search/novelty.py) | Redundancy screening; behavioral signature is domain-defined |
| §3.3.2, Eqs. (5)–(6) | Feature-cell elites, parent sampling, island migration | [`Database`, `FeatureAxes`](../TU/search/database.py) | Archive and population mechanism |
| §3.4.1, Eqs. (7)–(9) | Progressive stages, advancement and measured cost | [`Stage`, `StageResult`, `Cascade`](../TU/search/cascade.py) | Stage execution, early stopping and ordered evidence; stage names vary by domain |
| §3.4.2, Eq. (10) | Failure evidence and component diagnostics | [`Context`](../TU/search/operators.py), [`_ablation`](../TU/search/loop.py) | Shared feedback path; ablation execution is optional and domain-specific |
| §3.5, Algorithm 1 | Coupled search and evaluation | [`run_search`](../TU/search/loop.py) | Selected original loop; complete runtime dependencies omitted |
| §3.5 | Independent final assessment | [`holdout`](../TU/search/domain.py) and release documentation | Holdout declaration is included; final assessment pipelines are not |

Code field names follow the supplied implementation, rather than pretending that mathematical notation is the source API. For example, `minimise` determines score orientation; `kill_worse_than` is an objective-space gate, while Eq. (8) expresses its threshold in oriented score space. A cascade completing all stages does not itself establish an independent validation result. The search loop additionally checks the returned numerical objective before archival.

## Transportation tasks

| Manuscript | Public entry | Included | Not established or not included |
|---|---|---|---|
| §4.2, Figs. 6–7, Tables 2–3 | [`ngsim.py`](../TU/search/adapters/ngsim.py), [`symbolic.py`](../TU/science/symbolic.py), [`tree.py`](../TU/science/tree.py) | Symbolic-domain adapter and expression representation/search | Dataset episodes, calibration outputs, exact final TU-RS/TU-SS artifacts and complete benchmarking |
| §4.2.3, Eqs. (13)–(14) | [`tu_ars.py`](../TU/models/tu_ars.py) | Explicit equation transcription of TU-ARS | Fitted absolute gains and final replay pipeline |
| §4.3.1, Fig. 8, Table 4 | [`ngsim_nn.py`](../TU/search/adapters/ngsim_nn.py) | Neural candidate interface, architectural neighborhoods and evaluation stages | Final TU-NGSIM weights, complete training inputs and final experimental artifact |
| §4.3.2–4.3.3, Figs. 9–10, Table 5 | [`onsite_vru_nn.py`](../TU/search/adapters/onsite_vru_nn.py) | OnSiteVRU candidate and neural evaluation interface | Dataset, worker/domain execution stack and final TU-VRU checkpoint |
| §4.4, Fig. 11 | [`signal.py`](../TU/search/adapters/signal.py) | Executable controller search adapter; updated Fig. 11 and held-out results are documented separately | Complete simulator, discovered 45-line controller artifact, held-out experiment bundle |
| §4.5.1–4.5.2, Fig. 12, Tables 6–7 | [`network.py`](../TU/search/adapters/network.py) | Network strategy search adapter | Frozen TU-Topology/TU-Incident execution artifacts and extended comparison package |
| §4.5.1, Eq. (18) | [`tu_topology.py`](../TU/models/tu_topology.py) | Explicit distance–degree green-allocation equation transcription | Complete timing policy, phase feasibility checks and simulator execution |
| §4.5.3, Fig. 13, Table 8 | [`RESULTS.md`](RESULTS.md) and attributed figure excerpt | Validation delay and incident-loss recovery summary | TESS NG/Wulinmen adapter and calibrated scenario assets are not included |

The public file set was selected from a supplied development archive. This map establishes conceptual and source-level correspondence, not identity with a frozen experiment commit. See [release scope](../RELEASE_SCOPE.md) and [source manifest](source_manifest.json).
