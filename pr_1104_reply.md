Thank you for the independent reproduction and the boundary guidance. Key correction taken: **construction-time validation alone is not established**, because runtime bindings/exposure and per-turn scope can differ from constructor inputs — the warning in the current head of this PR may fire on names that a per-turn scope would legitimately resolve.

I'll rework this PR to locate the authoritative per-turn resolution boundary (the brain entry owner's spec filtering vs the plan path's `forced_tool_unavailable`) and propose the public error/metadata contract there before any implementation lands. Per your constraints: no fuzzy-name correction, no fallback execution, no second registry, no blanket retries; unavailable names distinguished from permission/exposure denial.

Updated head to follow — please hold review until then.
