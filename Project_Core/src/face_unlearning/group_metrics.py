"""Paired identity-macro changes from Original; positive delta means improvement."""

import math


def group_deltas(original, current, groups, forgotten=()):
    def indexed(rows):
        result = {}
        for row in rows:
            identity = str(row["identity"])
            if identity in result:
                raise ValueError("Duplicate identity metric row")
            if int(row["queries"]) <= 0:
                raise ValueError("Query count must be positive")
            for metric in ("rank1", "map"):
                value = float(row[metric])
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("Retrieval metrics must be finite fractions")
            result[identity] = row
        return result

    before, after = indexed(original), indexed(current)
    groups = {str(k): v for k, v in groups.items()}
    forgotten = {str(i) for i in forgotten}
    if not before or set(before) != set(after) or set(before) != set(groups):
        raise ValueError("Original/current/group identity sets must match exactly")
    if not forgotten <= set(before):
        raise ValueError("Unknown forgotten identity")
    if any(int(before[i]["queries"]) != int(after[i]["queries"]) for i in before):
        raise ValueError("Paired query counts must match")
    output = []
    scopes = {"all": set(before), "forgotten": forgotten, "retained": set(before) - forgotten}
    for scope, identities in scopes.items():
        for group in ["all", *sorted(set(groups.values()))]:
            selected = sorted(i for i in identities if group == "all" or groups[i] == group)
            if not selected:
                continue
            row = {
                "scope": scope,
                "group": group,
                "identities": len(selected),
                "queries": sum(int(after[i]["queries"]) for i in selected),
                "aggregation": "unweighted identity mean",
                "delta_sign": "current_minus_original",
            }
            for metric in ("rank1", "map"):
                row[f"original_{metric}"] = sum(float(before[i][metric]) for i in selected) / len(
                    selected
                )
                row[metric] = sum(float(after[i][metric]) for i in selected) / len(selected)
                row[f"delta_{metric}"] = row[metric] - row[f"original_{metric}"]
            output.append(row)
    return output
