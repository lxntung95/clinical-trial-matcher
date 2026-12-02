import re

import httpx

API = "https://clinicaltrials.gov/api/v2/studies"
# Age and sex are filtered after the search, so fetch more than the caller needs.
PAGE_SIZE = 50
YEARS_PER = {"year": 1, "month": 1 / 12, "week": 1 / 52, "day": 1 / 365, "hour": 1 / 8760, "minute": 1 / 525600}


def _years(age: str) -> float:
    """'18 Years' or '6 Months' -> years."""
    number, unit = age.split()
    return float(number) * YEARS_PER[unit.lower().rstrip("s")]


def _fits(eligibility: dict, age: int, sex: str) -> bool:
    if eligibility.get("sex", "ALL") not in ("ALL", sex.upper()):
        return False
    low, high = eligibility.get("minimumAge"), eligibility.get("maximumAge")
    return (not low or _years(low) <= age) and (not high or age <= _years(high))


async def search(condition: str, age: int, sex: str, limit: int) -> tuple[list[dict], str]:
    """Recruiting trials for the condition whose structured age and sex limits admit the patient.
    Each is {"nct_id", "title", "criteria"}; criteria is the trial's free-text inclusion/exclusion list.
    Also returns the query URL, so a reader can repeat the search."""
    params = {
        "query.cond": condition,
        "filter.overallStatus": "RECRUITING",
        "pageSize": PAGE_SIZE,
        "fields": "NCTId,BriefTitle,EligibilityModule",
    }
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(API, params=params)
        response.raise_for_status()
    trials = []
    for study in response.json()["studies"]:
        protocol = study["protocolSection"]
        eligibility = protocol["eligibilityModule"]
        if eligibility.get("eligibilityCriteria") and _fits(eligibility, age, sex):
            trials.append(
                {
                    "nct_id": protocol["identificationModule"]["nctId"],
                    "title": protocol["identificationModule"]["briefTitle"],
                    # The text is markdown ('\\>', '\\['). Unescape it, or models quote it without the backslashes.
                    "criteria": re.sub(r"\\([^\w\s])", r"\1", eligibility["eligibilityCriteria"]),
                }
            )
    return trials[:limit], str(response.url)
