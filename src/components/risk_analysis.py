"""Engineering rules, risk level, likely reasons and next steps."""
OSF_LIMIT = {"L": 11000, "M": 12000, "H": 13000}

ACTIONS = {
    "HDF": ("Heat dissipation", "Check cooling and airflow; review low-speed operation."),
    "PWF": ("Power", "Check torque/speed settings, drive and power supply; return to 3500-9000 W."),
    "OSF": ("Overstrain", "Reduce torque or replace the tool before the next heavy job."),
    "TWF": ("Tool wear", "Inspect the tool and schedule replacement."),
}


def check_rules(row):
    """Thresholds published in the AI4I 2020 dataset description."""
    found = []
    dt, rpm, power = row["temp_diff_k"], row["Rotational speed [rpm]"], row["power_w"]
    wear, strain = row["Tool wear [min]"], row["wear_torque"]
    if dt < 8.6 and rpm < 1380:
        found.append(("HDF", f"temp difference {dt:.1f} K < 8.6 K and speed {rpm:.0f} rpm < 1380"))
    if power < 3500 or power > 9000:
        found.append(("PWF", f"power {power:.0f} W outside 3500-9000 W"))
    limit = OSF_LIMIT[row["Type"]]
    if strain > limit:
        found.append(("OSF", f"wear x torque {strain:.0f} > {limit} for type {row['Type']}"))
    if wear >= 200:
        found.append(("TWF", f"tool wear {wear:.0f} min is at or beyond 200 min"))
    return found


def rule_predict(df):
    # TWF is a random wear window, so it warns but does not count as a failure
    return df.apply(lambda r: int(any(m != "TWF" for m, _ in check_rules(r))), axis=1).to_numpy()


def investigate(row, score, threshold, contributions):
    """contributions: list of (feature, log_odds) from the logistic regression."""
    evidence = check_rules(row)
    if score >= threshold or any(m != "TWF" for m, _ in evidence):
        level, decision = "HIGH", "Hold the job and send an engineer to inspect before continuing."
    elif evidence or score >= threshold / 3:
        level, decision = "MEDIUM", "Continue with monitoring; plan an inspection at the next stop."
    else:
        level, decision = "LOW", "Continue normal operation."

    steps = [ACTIONS[m][1] for m, _ in evidence]
    if level != "LOW" and not steps:
        steps = ["No documented failure condition matched: inspect manually and log the finding."]

    top = sorted(contributions, key=lambda t: t[1], reverse=True)[:3]
    
    return {
        "risk_level": level,
        "risk_score": round(float(score), 3),
        "decision_summary": decision,
        "likely_reasons": [{"mode": ACTIONS[m][0], "evidence": e} for m, e in evidence],
        "top_risk_factors": [{"feature": n, "log_odds": round(float(c), 2)} for n, c in top if c > 0],
        "next_steps": steps,
    }