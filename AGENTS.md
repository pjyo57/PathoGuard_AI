# Coding Agent Instructions

## Source of Truth

Read SPEC.md before implementing any feature.

## Engineering Rules

- Use modular Python code.
- Use type hints and explicit interfaces.
- Keep configuration separate from implementation.
- Write tests for critical behavior.
- Do not hardcode credentials or absolute paths.
- Do not commit datasets or model weights to Git.
- Use identical preprocessing during training and serving.
- Record model and dataset versions.

## Safety Rules

- Never fabricate experimental results.
- Never fabricate medical citations.
- Never expose ground-truth labels during inference.
- Never allow an LLM to override a model prediction.
- Never bypass human review requirements.
- Reject invalid inputs explicitly.
- Do not claim clinical validation.

## Agent Workflow

1. Read the specification.
2. Identify relevant files.
3. Implement the smallest complete change.
4. Run relevant tests.
5. Report actual test results.
6. Record agent contributions.

## Definition of Done

A feature is complete only when:
- Implementation exists.
- Relevant tests pass.
- Documentation is updated.
- Known limitations are disclosed.

Record AI-assisted changes in reports/agent_log.md.
