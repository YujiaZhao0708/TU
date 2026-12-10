# TU manuscript synchronization

The project page, result summary, and paper–code map are synchronized to the author-supplied **TRC_Jeremy (25).pdf**, a 28-page manuscript, on **10 December 2026**.

Manuscript SHA-256: `7a3fdb73066059f86571a0a8b529c6a8721fa5253f7b5a582ffa2b443bf6fa9e`.

## Content reflected in this update

- **Signal control (§4.4.2; Fig. 11):** overall held-out mean delay is 6.67 s/veh for TU-Adaptive and 6.93 s/veh for optimized fixed timing. The manuscript reports a 3.7% reduction. Peak and direction-swapping reductions are 6.6% and 4.0%; flat-demand performance is comparable. The additional comparison reports reductions of 8.3% in the P95 metric and 7.4% in stops.
- **Separate demand-reversal experiment:** the reported 69.3% mean-waiting-time reduction remains unchanged and is presented separately from the held-out mean-delay result.
- **Multimodal prediction (§4.3.3):** the description emphasizes motion-mode representation, confidence assignment, candidate rescoring, and parameter-sweep evidence. The extended headline scores remain 2.45 m five-second RMSE on NGSIM and 0.805 w-mAP on OnSiteVRU.
- **Wulinmen (§4.5.3; Table 8):** A7 has 19.19 s/veh validation delay, a 25.48% reduction from A0, and 42.49% incident-loss recovery. The full comparison, including A5 at 18.63 s/veh, remains available in the result notes.
- **Figures:** Fig. 11 is replaced with the current manuscript figure. The seven other published figure excerpts were compared against the new PDF and are pixel-identical. All figure source records now identify the current manuscript.
- **Method correspondence:** the section/equation mapping remains applicable. The shared-method equations and the two published equation transcriptions are unchanged; the existing selected implementation files are retained.

Signal-control percentages are reproduced as reported in the manuscript. Displayed delay values are rounded and may not recover the same percentage precision when used to recalculate a reduction.

This update synchronizes the research presentation. It does not add a new experimental run, trained checkpoint, simulator artifact, or complete reproduction package. See [release scope](../RELEASE_SCOPE.md), [results](RESULTS.md), and [paper–code correspondence](PAPER_CODE_MAP.md).
