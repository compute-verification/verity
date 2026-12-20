"""Training experiments. Keep task predicates, circuit measurements and GPU observations separate."""


def require(condition, message):
    if not condition:
        raise ValueError(message)
