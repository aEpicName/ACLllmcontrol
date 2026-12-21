# Security Policy

## Research & Non-Clinical Disclaimer

**ACLllmcontrol** is strictly an **academic research and simulation framework** built on MuJoCo physics simulation. It is **not** a certified medical device and must **not** be used for clinical diagnosis, surgical planning, or real-patient robotic procedures.

## Credential & Data Safety

- Never commit `h4_user_config.json`, `api_key.txt`, `.env`, or any file containing real API keys, tokens, or personal data.
- Local API keys are loaded strictly into process memory by `scripts/launch_h4.py` and are never written to `runs/<run_id>/config.json` or trace archives.
- Before pushing any commit, run the built-in privacy audit:

```bash
python src/governance/h4_run_manager.py privacy-check
```

## Reporting a Vulnerability

If you discover a security vulnerability (such as secret leakage, safety-shield bypass, or audit-trail integrity flaws), please **do not** open a public issue. Instead, report it privately via **GitHub Security Advisories**:

- https://github.com/hmmmmmm555/ACLllmcontrol/security/advisories/new

Please include reproduction steps, affected module paths, and potential impact.
