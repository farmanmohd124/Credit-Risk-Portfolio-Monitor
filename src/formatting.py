def ordinal(n: int) -> str:
    remainder_100 = n % 100
    suffix = "th" if 10 <= remainder_100 <= 20 else {
        1: "st",
        2: "nd",
        3: "rd",
    }.get(n % 10, "th")
    return f"{n}{suffix}"
