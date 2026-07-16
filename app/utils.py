import re

def is_valid_meet_link(link: str):
    pattern = r"https://meet\.google\.com/[a-z]{3}-[a-z]{4}-[a-z]{3}"
    return re.match(pattern, link)