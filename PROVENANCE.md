# Provenance and scope

This repository documents an independent UR5 adaptation of [Robbyant/lingbot-va at 7c6ffa9](https://github.com/Robbyant/lingbot-va/tree/7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb). [Causal World Modeling for Robot Control](https://arxiv.org/abs/2601.21998) describes the upstream research. The authors of that project developed the base model and released its code and weights.

I collected demonstrations with two cameras, adapted the action representation, fine-tuned the model, integrated it with the physical system and analyzed timing and task outcomes. The [video index](docs/media.md) identifies the selected excerpts. The offline audit tools and browser report were built to make the results inspectable. AI tools assisted with implementation, analysis and documentation. Trial-level correctness comes from manual review, including object identity. The compact exports retain counts, decisions and elapsed durations. They omit absolute time, calibration files, device identifiers, machine paths, raw trajectories and model weights.

## Upstream changes

The [adaptation patch](patches/ur5-adaptation.patch) includes excerpts of upstream code and changes to the dataset loader, training loop, distributed setup, imports, configuration and first-chunk conditioning. The patch was prepared for a clean upstream checkout. The first-chunk fix was originally applied via a separate model wrapper. The patch integrates the same operation into the upstream inference loop. See [training and alignment](docs/training.md) for what has been tested.

Upstream notices are retained in the source context where present. The [Apache License 2.0 text](third_party/LingBot-VA-Apache-2.0.txt) accompanies the upstream material, including code credited to the Robbyant and Alibaba Wan teams. This project does not provide dataset or model redistribution rights.

The published tools operate offline. Connecting hardware requires an independent review of the installation, calibration, workspace, control interfaces and physical safeguards. This repository contains no motion client.

## Follow-up recordings

The step-60 composite comes from the December 14 hardware session. Its added labels distinguish predictions from recorded observations. The December 17 asynchronous implementation and hardware runs were a collaborative follow-up. The published MP4 covers the completed run, and the timing export covers all four runs. The original 20-trial evaluation used synchronous control. See [recording and timing methods](docs/async.md).
