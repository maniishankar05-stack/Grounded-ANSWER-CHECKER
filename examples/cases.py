"""Three self-written examples for the CLI and README."""

CASES = [
    {
        "name": "Fully supported",
        "reference": "Refunds are available within 30 days for unopened items.",
        "answer": "Unopened items can be refunded within 30 days.",
    },
    {
        "name": "Unsupported",
        "reference": "Refunds are available within 30 days for unopened items.",
        "answer": "Opened items can be refunded within 60 days.",
    },
    {
        "name": "Partially supported",
        "reference": "Refunds are available within 30 days for unopened items.",
        "answer": "Unopened items can be refunded within 30 days, and return shipping is free.",
    },
]
