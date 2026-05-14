# Research Positioning

## Relation to the person's background

This prototype aligns with Tianjun Mo's background in computer engineering, applied machine learning, adaptive decision models, experimentation workflows, and AI-assisted engineering systems. His experience includes ML-based decision models for recommending confirmation methods during registration, adaptive logic in signup flows, context-engineered AI agents for experimentation, LLM-based diagram generation, and NLP-based incident categorization.

The repository focuses on a narrow research question within that background: how to compare a fixed verification rule with a lightweight learned routing policy under a reproducible conversion-versus-risk objective.

## Practical relevance of the problem

Many registration and onboarding systems must decide when to add confirmation steps. Too little confirmation can allow abusive registrations. Too much confirmation can create unnecessary friction for legitimate users. A small routing policy is therefore a practical setting for studying adaptive decisioning, risk scoring, and experiment evaluation.

This prototype does not claim to solve production identity or platform integrity problems. Instead, it isolates one technically meaningful subproblem that can be studied with synthetic data on a laptop.

## Demonstration of technical implementation ability

The project demonstrates technical ability through:

- A reproducible synthetic data generator with controlled latent risk structure.
- A baseline threshold router for comparison.
- A scikit-learn model pipeline with preprocessing and cost-sensitive decisioning.
- Metrics that reflect both friction and risk-control objectives.
- Segment-level analysis to inspect routing behavior across contexts.
- Scripted experiment execution and saved visual outputs.
- Basic tests to check core functionality.

The code is intentionally lightweight and modular. This makes it suitable as a research prototype rather than a broad product implementation.
