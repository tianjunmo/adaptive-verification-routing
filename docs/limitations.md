# Limitations

This repository is a research prototype with controlled synthetic data. Its limitations are important:

1. **Synthetic labels**: The abuse labels are generated from a known simulation process. They do not validate performance on real registration traffic.
2. **Simplified action space**: The prototype only compares three route types: `silent`, `sms`, and `document`.
3. **Simplified costs**: Conversion loss and abuse-reduction assumptions are fixed constants, not measured operational values.
4. **No adversarial adaptation**: The simulation does not model attackers changing behavior after policy changes.
5. **No fairness guarantees**: Segment-level metrics are reported, but the policy does not enforce fairness, calibration, or equalized error constraints.
6. **No online experimentation layer**: The project does not include A/B testing, guardrail monitoring, rollback logic, or live experimentation infrastructure.
7. **No privacy or security architecture**: It avoids real personal data and does not implement production data governance controls.

The results should be interpreted only as evidence that the method is technically implemented and reproducible, not as evidence that it is ready for deployment.
