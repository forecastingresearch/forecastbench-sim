"""Every job module; importing this package registers them all."""

from fbsim_live.jobs import (  # noqa: F401
    curate_round,
    gen_freeciv,
    gen_micropolis,
    list_worlds,
    publish_questions,
)
