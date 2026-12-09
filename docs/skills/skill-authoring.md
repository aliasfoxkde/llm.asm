# Skill authoring standard

Repository skills use one directory per skill under `.agents/skills/<kebab-case-name>/`, with a `SKILL.md` entrypoint.

## Required structure

```markdown
---
name: skill-name
description: One-sentence description including when the agent should use it.
---

# Skill title

## Trigger
## Prerequisites
## Required context
## Procedure
## Tools and fallback
## Outputs
## Verification
## Safety and stop conditions
## References
```

## Authoring rules

- Keep the task scope narrow and trigger precise. Avoid descriptions such as "use for all work".
- State explicit prerequisites and which task/docs must be read.
- Give deterministic ordered steps and expected files/outputs.
- Discover tools at runtime; list capability types, not assumed installations.
- Include safe fallbacks and stop conditions for destructive, privileged, hardware or unsupported operations.
- Define validation and evidence outputs.
- Link to authoritative research, tasks, practices and instructions instead of copying them.
- Avoid including secrets, private user data, model weights or long raw logs.
- Test the skill against at least one representative task and record review date/version.

A skill does not grant permissions, install tools or replace user approval. Register every skill in [registry.md](registry.md).
