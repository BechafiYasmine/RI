
"""
LAB 4 - LANGUAGE MODELS FOR INFORMATION RETRIEVAL
USTHB - M2 SII - Information Retrieval

Models:
    1. Unsmoothed Language Model (MLE)
    2. Add-1 (Laplace) Smoothing
    3. Good-Turing Smoothing (Approximated)
    4. Jelinek-Mercer Smoothing (lambda = 0.4)
    5. Dirichlet Smoothing

Uses the Document-Term files generated in LAB 1.

Expected file format:
    document_id term frequency weight

Documents:
    D1.txt ... D6.txt
"""

from pathlib import Path
from collections import Counter
from math import log

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from nltk.stem import PorterStemmer


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# Change this path if your LAB 1 results are stored elsewhere.
INDEX_DIR = BASE_DIR.parent / "TP1" / "results" / "regex_porter"

DOCUMENT_IDS = [f"D{i}" for i in range(1, 7)]

LAMBDA = 0.4

TEST_QUERIES = {
    "q1": "large language models for information retrieval and ranking",
    "q2": "LLM for information retrieval and Ranking",
    "q3": "query Reformulation in information retrieval",
    "q4": "ranking Documents",
    "q5": "Optimizing recommendation systems with LLMs by leveraging item metadata",
}

EPSILON = 1e-12


# ============================================================
# 2. NLP TOOLS - SAME PIPELINE AS LAB 1
# ============================================================

nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english"))
TOKENIZER = RegexpTokenizer(r"\w+")
STEMMER = PorterStemmer()


def preprocess(text):
    """Tokenize, lowercase, remove stopwords and apply Porter stemming."""

    tokens = TOKENIZER.tokenize(text)

    tokens = [token.lower() for token in tokens]

    tokens = [
        token for token in tokens
        if token not in STOP_WORDS
    ]

    return [STEMMER.stem(token) for token in tokens]


# ============================================================
# 3. LOAD LAB 1 DOCUMENT-TERM FILES
# ============================================================

def find_index_directory():

    possible_dirs = [
        INDEX_DIR,
        BASE_DIR.parent / "TP1" / "results" / "split_porter",
        BASE_DIR / "results" / "regex_porter",
        BASE_DIR / "regex_porter",
        BASE_DIR / "results" / "split_porter",
    ]

    for directory in possible_dirs:

        if directory.exists() and all(
            (directory / f"{doc_id}.txt").exists()
            for doc_id in DOCUMENT_IDS
        ):
            return directory

    raise FileNotFoundError(
        "Could not find LAB 1 Document-Term files.\n"
        f"Expected location: {INDEX_DIR}\n"
        "Please change INDEX_DIR."
    )


def load_documents():

    directory = find_index_directory()

    # Store term frequencies for each document.
    document_frequencies = {
        doc_id: {} for doc_id in DOCUMENT_IDS
    }

    for doc_id in DOCUMENT_IDS:

        file_path = directory / f"{doc_id}.txt"

        with open(file_path, "r", encoding="utf-8") as file:

            for line_number, line in enumerate(file, start=1):

                parts = line.strip().split()

                if not parts:
                    continue

                if len(parts) != 4:
                    raise ValueError(
                        f"Invalid line {line_number} in {file_path}"
                    )

                file_doc_id, term, frequency, weight = parts

                if file_doc_id != doc_id:
                    raise ValueError(
                        f"Incorrect document ID in {file_path}"
                    )

                document_frequencies[doc_id][term] = int(frequency)

    print("Loaded documents from:", directory)

    return document_frequencies


# ============================================================
# 4. BUILD COLLECTION STATISTICS
# ============================================================

def build_collection_statistics(document_frequencies):

    # Vocabulary of each document.
    document_vocabularies = {
        doc_id: set(frequencies.keys())
        for doc_id, frequencies in document_frequencies.items()
    }

    # Vocabulary of the entire collection.
    collection_vocabulary = set()

    for vocabulary in document_vocabularies.values():
        collection_vocabulary.update(vocabulary)

    # Total frequency of each term in the collection.
    collection_frequencies = Counter()

    for frequencies in document_frequencies.values():

        for term, freq in frequencies.items():
            collection_frequencies[term] += freq

    # Length of each document.
    document_lengths = {
        doc_id: sum(frequencies.values())
        for doc_id, frequencies in document_frequencies.items()
    }

    # Average document length.
    average_document_length = (
        sum(document_lengths.values()) / len(DOCUMENT_IDS)
    )

    # Total number of terms in the collection.
    collection_length = sum(collection_frequencies.values())

    return (
        document_vocabularies,
        collection_vocabulary,
        collection_frequencies,
        document_lengths,
        average_document_length,
        collection_length,
    )


# ============================================================
# 5. QUERY PREPROCESSING
# ============================================================

def build_query_terms(query):

    return preprocess(query)


# ============================================================
# 6. COLLECTION LANGUAGE MODEL
# ============================================================

def collection_probability(term, collection_frequencies,
                           collection_length):

    if collection_length == 0:
        return 0.0

    return (
        collection_frequencies.get(term, 0)
        / collection_length
    )


# ============================================================
# 7. MODEL 1 - UNSMOOTHED LANGUAGE MODEL (MLE)
# ============================================================

def mle_probability(term, document_id, document_frequencies,
                    document_lengths):

    tf = document_frequencies[document_id].get(term, 0)

    doc_length = document_lengths[document_id]

    if doc_length == 0:
        return 0.0

    return tf / doc_length


def mle_score(query_terms, document_id,
              document_frequencies, document_lengths):

    score = 0.0

    for term in query_terms:

        probability = mle_probability(
            term,
            document_id,
            document_frequencies,
            document_lengths,
        )

        # Avoid log(0).
        score += log(max(probability, EPSILON))

    return score


# ============================================================
# 8. MODEL 2 - ADD-1 (LAPLACE) SMOOTHING
# ============================================================

def laplace_probability(term, document_id,
                        document_frequencies,
                        document_lengths,
                        vocabulary_size):

    tf = document_frequencies[document_id].get(term, 0)

    doc_length = document_lengths[document_id]

    return (
        (tf + 1)
        / (doc_length + vocabulary_size)
    )


def laplace_score(query_terms, document_id,
                  document_frequencies,
                  document_lengths,
                  vocabulary_size):

    score = 0.0

    for term in query_terms:

        probability = laplace_probability(
            term,
            document_id,
            document_frequencies,
            document_lengths,
            vocabulary_size,
        )

        score += log(max(probability, EPSILON))

    return score


# ============================================================
# 9. MODEL 3 - GOOD-TURING SMOOTHING (APPROXIMATED)
# ============================================================

def good_turing_probabilities(document_id,
                              document_frequencies,
                              document_lengths,
                              collection_vocabulary):

    frequencies = document_frequencies[document_id]

    doc_length = document_lengths[document_id]

    # Count-of-counts:
    # N_r = number of terms occurring exactly r times.
    count_of_counts = Counter(frequencies.values())

    # Number of terms occurring once.
    N1 = count_of_counts.get(1, 0)

    # Total probability mass reserved for unseen terms.
    if doc_length == 0:
        unseen_mass = 1.0
    else:
        unseen_mass = N1 / doc_length

    unseen_terms = collection_vocabulary - set(frequencies.keys())

    probabilities = {}

    # Calculate adjusted frequencies for observed terms.
    adjusted_frequencies = {}

    for term, frequency in frequencies.items():

        Nr = count_of_counts[frequency]
        Nr_next = count_of_counts.get(frequency + 1, 0)

        if Nr > 0 and Nr_next > 0:

            adjusted_frequency = (
                (frequency + 1) * Nr_next / Nr
            )

        else:
            # Approximation when the next count is unavailable.
            adjusted_frequency = frequency

        adjusted_frequencies[term] = adjusted_frequency

    # Normalize observed probabilities to the remaining mass.
    total_adjusted = sum(adjusted_frequencies.values())

    seen_mass = 1.0 - unseen_mass

    for term, adjusted_frequency in adjusted_frequencies.items():

        if total_adjusted > 0:

            probabilities[term] = (
                adjusted_frequency / total_adjusted
            ) * seen_mass

        else:
            probabilities[term] = 0.0

    # Distribute unseen probability mass over unseen
    # terms in the collection vocabulary.
    if unseen_terms:

        unseen_probability = (
            unseen_mass / len(unseen_terms)
        )

        for term in unseen_terms:
            probabilities[term] = unseen_probability

    return probabilities


def good_turing_score(query_terms, document_id,
                      document_frequencies,
                      document_lengths,
                      collection_vocabulary):

    probabilities = good_turing_probabilities(
        document_id,
        document_frequencies,
        document_lengths,
        collection_vocabulary,
    )

    score = 0.0

    for term in query_terms:

        probability = probabilities.get(term, 0.0)

        score += log(max(probability, EPSILON))

    return score


# ============================================================
# 10. MODEL 4 - JELINEK-MERCER SMOOTHING
# ============================================================

def jelinek_mercer_probability(term, document_id,
                               document_frequencies,
                               document_lengths,
                               collection_frequencies,
                               collection_length):

    # Probability according to the document.
    p_document = mle_probability(
        term,
        document_id,
        document_frequencies,
        document_lengths,
    )

    # Probability according to the collection.
    p_collection = collection_probability(
        term,
        collection_frequencies,
        collection_length,
    )

    # Jelinek-Mercer formula.
    probability = (
        LAMBDA * p_document
        + (1 - LAMBDA) * p_collection
    )

    return probability


def jelinek_mercer_score(query_terms, document_id,
                         document_frequencies,
                         document_lengths,
                         collection_frequencies,
                         collection_length):

    score = 0.0

    for term in query_terms:

        probability = jelinek_mercer_probability(
            term,
            document_id,
            document_frequencies,
            document_lengths,
            collection_frequencies,
            collection_length,
        )

        score += log(max(probability, EPSILON))

    return score


# ============================================================
# 11. MODEL 5 - DIRICHLET SMOOTHING
# ============================================================

def dirichlet_probability(term, document_id,
                          document_frequencies,
                          document_lengths,
                          collection_frequencies,
                          collection_length,
                          mu):

    tf = document_frequencies[document_id].get(term, 0)

    doc_length = document_lengths[document_id]

    p_collection = collection_probability(
        term,
        collection_frequencies,
        collection_length,
    )

    # Dirichlet smoothing formula.
    probability = (
        tf + mu * p_collection
    ) / (
        doc_length + mu
    )

    return probability


def dirichlet_score(query_terms, document_id,
                    document_frequencies,
                    document_lengths,
                    collection_frequencies,
                    collection_length,
                    mu):

    score = 0.0

    for term in query_terms:

        probability = dirichlet_probability(
            term,
            document_id,
            document_frequencies,
            document_lengths,
            collection_frequencies,
            collection_length,
            mu,
        )

        score += log(max(probability, EPSILON))

    return score


# ============================================================
# 12. RANKING FUNCTION
# ============================================================

def rank_documents(query_terms, scoring_function):

    results = []

    for doc_id in DOCUMENT_IDS:

        score = scoring_function(doc_id)

        results.append((doc_id, score))

    # Highest log-likelihood first.
    return sorted(
        results,
        key=lambda item: (-item[1], item[0])
    )


# ============================================================
# 13. DISPLAY RESULTS
# ============================================================

def print_ranked_results(results, model_name):

    print(f"\n--- {model_name} ---")

    print(f"{'Rank':<8}{'Document':<15}{'Log Likelihood'}")

    print("-" * 42)

    for rank, (doc_id, score) in enumerate(results, start=1):

        print(
            f"{rank:<8}{doc_id:<15}{score:.6f}"
        )


# ============================================================
# 14. EXECUTE ALL FIVE MODELS
# ============================================================

def execute_lab4(document_frequencies):

    (
        document_vocabularies,
        collection_vocabulary,
        collection_frequencies,
        document_lengths,
        average_document_length,
        collection_length,
    ) = build_collection_statistics(document_frequencies)

    # Dirichlet parameter from the LAB 4 handout.
    mu = 0.3 * average_document_length

    vocabulary_size = len(collection_vocabulary)

    print("\n" + "=" * 70)
    print("COLLECTION STATISTICS")
    print("=" * 70)

    print("Number of documents:", len(DOCUMENT_IDS))
    print("Collection vocabulary size:", vocabulary_size)
    print("Collection length:", collection_length)

    print("\nDocument vocabulary sizes:")

    for doc_id in DOCUMENT_IDS:
        print(
            doc_id,
            ":",
            len(document_vocabularies[doc_id])
        )

    print("\nDocument lengths:", document_lengths)

    print(f"Average document length: {average_document_length:.2f}")

    print(f"Dirichlet mu: {mu:.2f}")

    print(f"Jelinek-Mercer lambda: {LAMBDA}")

    # --------------------------------------------------------
    # Execute each query.
    # --------------------------------------------------------

    for query_id, query_text in TEST_QUERIES.items():

        query_terms = build_query_terms(query_text)

        print("\n" + "=" * 70)
        print(query_id.upper(), ":", query_text)
        print("=" * 70)

        print("Preprocessed query:", query_terms)

        # 1. MLE
        results = rank_documents(
            query_terms,
            lambda doc_id: mle_score(
                query_terms,
                doc_id,
                document_frequencies,
                document_lengths,
            )
        )

        print_ranked_results(
            results,
            "1. Unsmoothed Language Model (MLE)"
        )

        # 2. Laplace
        results = rank_documents(
            query_terms,
            lambda doc_id: laplace_score(
                query_terms,
                doc_id,
                document_frequencies,
                document_lengths,
                vocabulary_size,
            )
        )

        print_ranked_results(
            results,
            "2. Add-1 (Laplace) Smoothing"
        )

        # 3. Good-Turing
        results = rank_documents(
            query_terms,
            lambda doc_id: good_turing_score(
                query_terms,
                doc_id,
                document_frequencies,
                document_lengths,
                collection_vocabulary,
            )
        )

        print_ranked_results(
            results,
            "3. Good-Turing Smoothing (Approximation)"
        )

        # 4. Jelinek-Mercer
        results = rank_documents(
            query_terms,
            lambda doc_id: jelinek_mercer_score(
                query_terms,
                doc_id,
                document_frequencies,
                document_lengths,
                collection_frequencies,
                collection_length,
            )
        )

        print_ranked_results(
            results,
            "4. Jelinek-Mercer Smoothing"
        )

        # 5. Dirichlet
        results = rank_documents(
            query_terms,
            lambda doc_id: dirichlet_score(
                query_terms,
                doc_id,
                document_frequencies,
                document_lengths,
                collection_frequencies,
                collection_length,
                mu,
            )
        )

        print_ranked_results(
            results,
            "5. Dirichlet Smoothing"
        )


# ============================================================
# 15. MAIN
# ============================================================

def main():

    document_frequencies = load_documents()

    execute_lab4(document_frequencies)

    print("\n" + "=" * 70)
    print("LAB 4 - LANGUAGE MODELS COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
