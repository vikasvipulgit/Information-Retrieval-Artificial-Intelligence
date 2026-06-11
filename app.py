import re
import math
from collections import defaultdict, Counter

import streamlit as st

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Information Retrieval System", layout="wide")
st.title("Information Retrieval System")

# ═══════════════════════════════════════════════════════════════════════════════
#  IR ENGINE  (pure-Python, no extra dependencies)
# ═══════════════════════════════════════════════════════════════════════════════

STOP_WORDS = set(
    "a an the is are was were be been being have has had do does did will would "
    "could should may might shall can need and or but if in on at by for with "
    "about against between into through during before after above below to from "
    "up down out off over under again further then once here there when where "
    "why how all both each few more most other some such no nor not only own "
    "same so than too very just i me my we our you your he him his she her its "
    "they them their what which who this that these those am".split()
)

# ── simple Porter-like stemmer suffix rules ───────────────────────────────────
_SUFFIX_RULES = [
    ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
    ("izer", "ize"), ("ising", "ise"), ("izing", "ize"), ("ational", "ate"),
    ("ation", "ate"), ("ator", "ate"), ("alism", "al"), ("iveness", "ive"),
    ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"),
    ("biliti", "ble"), ("ies", "i"), ("ness", ""), ("ment", ""), ("able", ""),
    ("ible", ""), ("ful", ""), ("ous", ""), ("ive", ""), ("ing", ""),
    ("tion", "t"), ("sion", "s"), ("ed", ""), ("er", ""), ("ly", ""), ("s", ""),
]

def _stem(word):
    if len(word) <= 3:
        return word
    for suffix, replacement in _SUFFIX_RULES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 2:
            return word[: len(word) - len(suffix)] + replacement
    return word


def tokenize(text):
    return re.findall(r"\b[a-zA-Z']+\b", text)


def preprocess(text, lower=True, remove_sw=True, stem=False):
    tokens = tokenize(text)
    steps = {"original_tokens": list(tokens)}

    if lower:
        tokens = [t.lower() for t in tokens]
    steps["after_lowercase"] = list(tokens)

    if remove_sw:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    steps["after_stopword_removal"] = list(tokens)

    if stem:
        tokens = [_stem(t) for t in tokens]
    steps["after_stemming"] = list(tokens)

    steps["final_tokens"] = list(tokens)
    return tokens, steps


# ── Inverted Index ─────────────────────────────────────────────────────────────
def build_inverted_index(doc_tokens: dict):
    index = defaultdict(lambda: defaultdict(list))
    for doc_id, tokens in doc_tokens.items():
        for pos, token in enumerate(tokens):
            index[token][doc_id].append(pos)
    return dict(index)


# ── TF-IDF + cosine ───────────────────────────────────────────────────────────
def build_tfidf(doc_tokens: dict):
    N = len(doc_tokens)
    all_terms = set(t for toks in doc_tokens.values() for t in toks)

    df = defaultdict(int)
    for toks in doc_tokens.values():
        for t in set(toks):
            df[t] += 1

    idf = {t: math.log((N + 1) / (df[t] + 1)) + 1 for t in all_terms}

    tfidf_matrix = {}
    for doc_id, toks in doc_tokens.items():
        cnt = Counter(toks)
        total = max(len(toks), 1)
        tfidf_matrix[doc_id] = {t: (cnt.get(t, 0) / total) * idf[t] for t in all_terms}

    return tfidf_matrix, idf


def cosine_score(query_tokens, tfidf_matrix, idf):
    q_cnt = Counter(query_tokens)
    q_total = max(len(query_tokens), 1)
    q_vec = {t: (q_cnt[t] / q_total) * idf.get(t, 0) for t in q_cnt}

    scores = {}
    for doc_id, doc_vec in tfidf_matrix.items():
        dot = sum(q_vec.get(t, 0) * doc_vec.get(t, 0) for t in q_vec)
        q_norm = math.sqrt(sum(v ** 2 for v in q_vec.values())) or 1
        d_norm = math.sqrt(sum(v ** 2 for v in doc_vec.values())) or 1
        scores[doc_id] = dot / (q_norm * d_norm)
    return scores


# ── BM25 ──────────────────────────────────────────────────────────────────────
def bm25_score(query_tokens, doc_tokens: dict, k1=1.5, b=0.75):
    N = len(doc_tokens)
    avg_dl = sum(len(t) for t in doc_tokens.values()) / max(N, 1)

    df = defaultdict(int)
    for toks in doc_tokens.values():
        for t in set(toks):
            df[t] += 1

    scores = defaultdict(float)
    for term in query_tokens:
        if term not in df:
            continue
        idf = math.log((N - df[term] + 0.5) / (df[term] + 0.5) + 1)
        for doc_id, toks in doc_tokens.items():
            tf = toks.count(term)
            dl = len(toks)
            denom = tf + k1 * (1 - b + b * dl / avg_dl)
            scores[doc_id] += idf * (tf * (k1 + 1)) / denom
    return dict(scores)


# ── Boolean retrieval ─────────────────────────────────────────────────────────
def boolean_search(query: str, index: dict, all_doc_ids: set):
    tokens = query.lower().split()
    result = set(all_doc_ids)
    pending_op = "AND"

    for token in tokens:
        if token in ("and", "or", "not"):
            pending_op = token.upper()
            continue
        matches = set(index.get(token, {}).keys())
        if pending_op == "AND":
            result &= matches
        elif pending_op == "OR":
            result |= matches
        elif pending_op == "NOT":
            result -= matches
            pending_op = "AND"
    return result


# ── Wildcard + edit-distance spelling correction ──────────────────────────────
def wildcard_search(pattern: str, index: dict):
    regex = re.compile("^" + re.escape(pattern).replace(r"\*", ".*") + "$")
    return sorted(t for t in index if regex.match(t))


def edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            tmp = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = tmp
    return dp[n]


def spell_suggest(word: str, vocabulary, max_dist: int = 2):
    return sorted(
        [(w, edit_distance(word, w)) for w in vocabulary if edit_distance(word, w) <= max_dist],
        key=lambda x: x[1],
    )[:10]


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("1. Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose .txt files", type=["txt"], accept_multiple_files=True
    )

    st.header("2. Preprocessing")
    do_lower = st.checkbox("Lowercase", value=True)
    do_sw = st.checkbox("Remove Stop Words", value=True)
    do_stem = st.checkbox("Stemming", value=False)

    st.header("3. Retrieval Technique")
    technique = st.selectbox("Method", ["TF-IDF / VSM", "BM25", "Boolean"])

    st.header("4. Result Settings")
    top_k = st.slider("Top-K results", 1, 20, 5)

    process_btn = st.button("Build Index", type="primary", use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE – parse & index on demand
# ═══════════════════════════════════════════════════════════════════════════════
if "corpus" not in st.session_state:
    st.session_state.corpus = {}           # doc_name → raw text
    st.session_state.doc_tokens = {}       # doc_name → final token list
    st.session_state.preproc_steps = {}    # doc_name → step dict
    st.session_state.index = {}
    st.session_state.tfidf_matrix = {}
    st.session_state.idf = {}
    st.session_state.indexed = False

if uploaded_files and process_btn:
    corpus, doc_tokens, preproc_steps = {}, {}, {}
    for f in uploaded_files:
        raw = f.read().decode("utf-8", errors="ignore")
        corpus[f.name] = raw
        tokens, steps = preprocess(raw, lower=do_lower, remove_sw=do_sw, stem=do_stem)
        doc_tokens[f.name] = tokens
        preproc_steps[f.name] = steps

    st.session_state.corpus = corpus
    st.session_state.doc_tokens = doc_tokens
    st.session_state.preproc_steps = preproc_steps
    st.session_state.index = build_inverted_index(doc_tokens)
    st.session_state.tfidf_matrix, st.session_state.idf = build_tfidf(doc_tokens)
    st.session_state.indexed = True
    st.sidebar.success(f"Indexed {len(corpus)} document(s).")

# ═══════════════════════════════════════════════════════════════════════════════
#  TABS
# ═══════════════════════════════════════════════════════════════════════════════
tab_docs, tab_pre, tab_idx, tab_search, tab_tol = st.tabs(
    ["Documents", "Preprocessing", "Index", "Search & Results", "Tolerant Retrieval"]
)

# ── Tab 1: Documents ──────────────────────────────────────────────────────────
with tab_docs:
    st.subheader("Uploaded Document Collection")
    if not st.session_state.corpus:
        st.info("Upload .txt files using the sidebar and click **Build Index**.")
    else:
        for name, text in st.session_state.corpus.items():
            with st.expander(f"📄 {name}  ({len(text.split())} words)"):
                st.text_area("Content", text, height=200, key=f"doc_{name}", disabled=True)

# ── Tab 2: Preprocessing ──────────────────────────────────────────────────────
with tab_pre:
    st.subheader("Preprocessing Pipeline — Intermediate Outputs")
    if not st.session_state.indexed:
        st.info("Build the index first (sidebar → **Build Index**).")
    else:
        chosen_doc = st.selectbox("Select document", list(st.session_state.preproc_steps.keys()))
        steps = st.session_state.preproc_steps[chosen_doc]

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Original tokens** (first 50)")
            st.write(steps["original_tokens"][:50])

            if do_lower:
                st.markdown("**After lowercase**")
                st.write(steps["after_lowercase"][:50])

        with col_b:
            if do_sw:
                st.markdown("**After stop-word removal**")
                st.write(steps["after_stopword_removal"][:50])

            if do_stem:
                st.markdown("**After stemming**")
                st.write(steps["after_stemming"][:50])

        st.markdown("---")
        st.markdown(f"**Final token count:** {len(steps['final_tokens'])}  |  "
                    f"**Unique terms:** {len(set(steps['final_tokens']))}")
        st.markdown("**Final token list (first 100)**")
        st.write(steps["final_tokens"][:100])

        st.markdown("**Term frequency (top 20)**")
        freq = Counter(steps["final_tokens"]).most_common(20)
        st.bar_chart({t: c for t, c in freq})

# ── Tab 3: Index ─────────────────────────────────────────────────────────────
with tab_idx:
    st.subheader("Inverted Index & TF-IDF Weights")
    if not st.session_state.indexed:
        st.info("Build the index first (sidebar → **Build Index**).")
    else:
        index = st.session_state.index
        tfidf = st.session_state.tfidf_matrix

        st.markdown(f"**Vocabulary size:** {len(index)} terms  |  "
                    f"**Documents:** {len(st.session_state.corpus)}")

        st.markdown("#### Inverted Index (postings list)")
        search_term = st.text_input("Look up a term in the index")
        if search_term:
            term = _stem(search_term.lower()) if do_stem else search_term.lower()
            postings = index.get(term, {})
            if postings:
                for doc_id, positions in postings.items():
                    st.write(f"**{doc_id}** → positions {positions[:20]}{'…' if len(positions)>20 else ''}")
            else:
                st.warning(f"Term **{term}** not in index.")
        else:
            st.markdown("*Enter a term above to inspect its postings list.*")

        with st.expander("Show full postings list (first 50 terms)"):
            for term, postings in list(index.items())[:50]:
                docs_str = ", ".join(f"{d}({len(p)})" for d, p in postings.items())
                st.write(f"**{term}**: {docs_str}")

        st.markdown("#### TF-IDF Weight Matrix (top 30 terms by avg weight)")
        avg_w = sorted(
            {t: sum(tfidf[d].get(t, 0) for d in tfidf) / len(tfidf) for t in index}.items(),
            key=lambda x: -x[1],
        )[:30]
        st.bar_chart({t: w for t, w in avg_w})

# ── Tab 4: Search & Results ───────────────────────────────────────────────────
with tab_search:
    st.subheader("Search")
    if not st.session_state.indexed:
        st.info("Build the index first (sidebar → **Build Index**).")
    else:
        query_raw = st.text_input("Enter query (for Boolean use AND / OR / NOT)")
        search_btn = st.button("Search", type="primary")

        if search_btn:
            if not query_raw.strip():
                st.error("Please enter a query.")
            else:
                q_tokens, _ = preprocess(query_raw, lower=do_lower, remove_sw=do_sw, stem=do_stem)
                st.markdown(f"**Query tokens after preprocessing:** `{q_tokens}`")

                if technique == "TF-IDF / VSM":
                    scores = cosine_score(q_tokens, st.session_state.tfidf_matrix, st.session_state.idf)
                elif technique == "BM25":
                    scores = bm25_score(q_tokens, st.session_state.doc_tokens)
                else:  # Boolean
                    matched = boolean_search(query_raw, st.session_state.index,
                                             set(st.session_state.corpus.keys()))
                    scores = {d: 1.0 for d in matched}

                ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]

                if not ranked or all(s == 0 for _, s in ranked):
                    st.warning("No matching documents found.")
                else:
                    st.markdown(f"#### Top-{top_k} Results  —  {technique}")
                    for rank, (doc_id, score) in enumerate(ranked, 1):
                        with st.expander(f"#{rank}  {doc_id}   (score: {score:.4f})"):
                            raw_text = st.session_state.corpus[doc_id]
                            # highlight query words
                            highlight = raw_text[:1000]
                            for qt in q_tokens:
                                highlight = re.sub(
                                    f"(?i)({re.escape(qt)})",
                                    r"**\1**",
                                    highlight,
                                )
                            st.markdown(highlight + ("…" if len(raw_text) > 1000 else ""))

                    st.markdown("#### Score Comparison")
                    st.bar_chart({d: s for d, s in ranked})

# ── Tab 5: Tolerant Retrieval ─────────────────────────────────────────────────
with tab_tol:
    st.subheader("Tolerant Retrieval")
    if not st.session_state.indexed:
        st.info("Build the index first (sidebar → **Build Index**).")
    else:
        index = st.session_state.index
        vocabulary = sorted(index.keys())

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Wildcard Search")
            wc_input = st.text_input("Wildcard query (use * as wildcard, e.g. `comput*`)")
            if st.button("Run Wildcard Search"):
                if wc_input:
                    matches = wildcard_search(wc_input.lower(), index)
                    if matches:
                        st.success(f"**{len(matches)} terms** matched `{wc_input}`")
                        st.write(matches)
                        docs_hit = set()
                        for m in matches:
                            docs_hit.update(index[m].keys())
                        st.markdown(f"**Documents containing these terms:** {', '.join(docs_hit)}")
                    else:
                        st.warning("No terms matched the wildcard pattern.")
                else:
                    st.error("Enter a wildcard pattern.")

        with col2:
            st.markdown("#### Spelling Correction (Edit Distance)")
            spell_input = st.text_input("Misspelled word")
            max_ed = st.slider("Max edit distance", 1, 3, 2)
            if st.button("Suggest Corrections"):
                if spell_input:
                    suggestions = spell_suggest(spell_input.lower(), vocabulary, max_dist=max_ed)
                    if suggestions:
                        st.success(f"Suggestions for **{spell_input}**:")
                        for word, dist in suggestions:
                            st.write(f"- `{word}`  (edit distance = {dist})")
                    else:
                        st.warning("No close matches found. Try increasing max edit distance.")
                else:
                    st.error("Enter a word to correct.")

        st.markdown("---")
        st.markdown("#### Bigram Index for Wildcard (k-gram approach)")
        if st.button("Show Bigram Index sample"):
            bigrams = defaultdict(set)
            for term in list(vocabulary)[:200]:
                padded = f"${term}$"
                for i in range(len(padded) - 1):
                    bigrams[padded[i:i+2]].add(term)
            st.markdown("**Sample bigrams and their term sets:**")
            for bg, terms in list(bigrams.items())[:15]:
                st.write(f"`{bg}` → {sorted(terms)[:8]}")
