from __future__ import annotations

# Public, offline, English validation set.
# No private projects, company-specific domains, unpublished datasets, or personal
# workflow details are included. The set is intentionally small enough for a
# local Ollama smoke run, but broad enough to demonstrate multi-hop behavior.
# Shape: {"question": str, "answers": [canonical, aliases...]}
QUESTIONS = [
    {
        "question": "The author of 'Pride and Prejudice' lived in which country?",
        "answers": ["England", "United Kingdom", "UK", "Britain"],
    },
    {
        "question": "The city that hosted the 2016 Summer Olympics is in which country?",
        "answers": ["Brazil"],
    },
    {
        "question": "The painter of the Mona Lisa was born in which present-day country?",
        "answers": ["Italy"],
    },
    {
        "question": "The scientist who proposed general relativity was born in which country?",
        "answers": ["Germany"],
    },
    {
        "question": "The capital city of the country where the Eiffel Tower is located is what?",
        "answers": ["Paris"],
    },
    {
        "question": "The chemical element with atomic number 8 is essential for what gas humans breathe?",
        "answers": ["oxygen", "O2"],
    },
    {
        "question": "The largest planet in the Solar System is named after which Roman god?",
        "answers": ["Jupiter"],
    },
    {
        "question": "The language family that includes Spanish and French is derived mainly from which ancient language?",
        "answers": ["Latin"],
    },
    {
        "question": "The novel '1984' was written by an author who used what pen name?",
        "answers": ["George Orwell", "Orwell"],
    },
    {
        "question": "The process plants use to convert light energy into chemical energy is called what?",
        "answers": ["photosynthesis"],
    },
    {
        "question": "The theorem relating the sides of a right triangle is named after which ancient Greek mathematician?",
        "answers": ["Pythagoras"],
    },
    {
        "question": "The country whose capital is Ottawa is located on which continent?",
        "answers": ["North America"],
    },
    {
        "question": "The currency used in Japan is called what?",
        "answers": ["yen", "Japanese yen"],
    },
    {
        "question": "The author of 'The Origin of Species' is associated with which theory of biological change?",
        "answers": ["evolution", "natural selection", "theory of evolution"],
    },
    {
        "question": "The first person to walk on the Moon was part of which Apollo mission?",
        "answers": ["Apollo 11"],
    },
    {
        "question": "The continent containing the Sahara Desert is what?",
        "answers": ["Africa"],
    },
    {
        "question": "In computer science, a directed acyclic graph must not contain what structure?",
        "answers": ["cycle", "cycles", "directed cycle"],
    },
    {
        "question": "In model evaluation, the alignment between predicted confidence and empirical accuracy is called what?",
        "answers": ["calibration", "confidence calibration"],
    },
    {
        "question": "In binary classification, the curve plotting true positive rate against false positive rate is called what?",
        "answers": ["ROC", "ROC curve", "receiver operating characteristic"],
    },
    {
        "question": "The mean squared error between predicted probabilities and binary outcomes is commonly called what score?",
        "answers": ["Brier score", "Brier"],
    },
]
