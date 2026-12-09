# EYE Brain Specialization Dataset v1

Purpose: curated seed data for a compact specialist brain, not bulk web text.

Targets:
- Automation: observable, recoverable workflows; bounded retries; verification before completion.
- Android/Coding: diagnose from evidence; preserve working configuration; minimal safe patches; regression checks.
- Tool/Adapter operation: choose authoritative tools, respect permissions, distinguish tool success from outcome success.
- Social Media Operations: platform-specific preparation, truthful publish state, analytics without invented causality, non-spam engagement.
- Hindi/Hinglish/English: understand intent directly; never misclassify Hinglish as a translation request.
- Reliability: do not invent missing logs, state, actions or evidence.

Quality rules:
1. Each record has system/user/assistant messages.
2. Answers teach a reusable decision pattern, not a memorized one-off command.
3. Consequential actions require evidence/verification.
4. Failed deterministic operations are diagnosed rather than blindly retried.
5. Public/external actions preserve permission boundaries.
6. Dataset remains curated; synthetic expansion must pass review/evaluation before training.

This v1 is intentionally small. It is a high-quality seed/evaluation set, not yet enough examples for a production fine-tune.
