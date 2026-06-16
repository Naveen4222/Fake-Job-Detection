def calculate_risk_score(is_fake, keyword_count):
    score = 0

    # ML prediction
    if is_fake:
        score += 60

    # Keywords
    score += keyword_count * 15

    # Cap at 100
    score = min(score, 100)

    return score


def risk_level(score):
    if score >= 70:
        return "High Risk"

    elif score >= 40:
        return "Medium Risk"

    return "Low Risk"