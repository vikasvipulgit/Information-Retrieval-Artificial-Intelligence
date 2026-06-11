import re
import math
from collections import defaultdict, Counter

import streamlit as st

# ── optional NLTK (stemming / lemmatization) ──────────────────────────────────
try:
    from nltk.stem import PorterStemmer as _PS, WordNetLemmatizer as _WNL
    import nltk
    for _pkg in ("wordnet", "averaged_perceptron_tagger", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{_pkg}" if _pkg != "averaged_perceptron_tagger"
                           else f"taggers/{_pkg}")
        except LookupError:
            nltk.download(_pkg, quiet=True)
    _stemmer = _PS()
    _lemmatizer = _WNL()
    NLTK_OK = True
except Exception:
    NLTK_OK = False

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

def _stem(word):
    if NLTK_OK:
        return _stemmer.stem(word)
    # fallback: simple suffix stripping
    rules = [
        ("ational","ate"),("tional","tion"),("enci","ence"),("anci","ance"),
        ("izer","ize"),("izing","ize"),("ation","ate"),("ator","ate"),
        ("alism","al"),("iveness","ive"),("fulness","ful"),("ousness","ous"),
        ("aliti","al"),("iviti","ive"),("biliti","ble"),("ness",""),
        ("ment",""),("able",""),("ible",""),("ing",""),("tion","t"),
        ("sion","s"),("ed",""),("er",""),("ly",""),("ies","i"),("s",""),
    ]
    if len(word) <= 3:
        return word
    for suffix, rep in rules:
        if word.endswith(suffix) and len(word) - len(suffix) >= 2:
            return word[:-len(suffix)] + rep
    return word


def _lemmatize(word):
    if NLTK_OK:
        return _lemmatizer.lemmatize(word)
    # fallback: very small irregular-verb / noun dictionary
    _irreg = {
        "ran":"run","gone":"go","went":"go","was":"be","were":"be","is":"be",
        "are":"be","been":"be","had":"have","has":"have","did":"do","does":"do",
        "better":"good","best":"good","worse":"bad","worst":"bad",
        "children":"child","mice":"mouse","feet":"foot","teeth":"tooth",
        "geese":"goose","men":"man","women":"woman","people":"person",
    }
    if word in _irreg:
        return _irreg[word]
    for suffix, rep in [("ies","y"),("es",""),("s",""),("ing",""),("ed","")]:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)] + rep
    return word


def _handle_hyphens(text):
    """Replace hyphens between words with a space (splits compound words)."""
    return re.sub(r"(?<=[a-zA-Z])-(?=[a-zA-Z])", " ", text)


def tokenize(text):
    return re.findall(r"\b[a-zA-Z']+\b", text)


def preprocess(text, lower=True, remove_sw=True, stem=False, lemmatize=False,
               handle_hyphens=True):
    steps = {}
    steps["original_tokens"] = tokenize(text)[:]

    # Step 1 – hyphen handling
    processed_text = _handle_hyphens(text) if handle_hyphens else text
    steps["after_hyphen_handling"] = tokenize(processed_text)[:]

    tokens = tokenize(processed_text)

    # Step 2 – lowercase
    if lower:
        tokens = [t.lower() for t in tokens]
    steps["after_lowercase"] = list(tokens)

    # Step 3 – stop-word removal
    if remove_sw:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    steps["after_stopword_removal"] = list(tokens)

    # Step 4 – stemming
    if stem:
        tokens = [_stem(t) for t in tokens]
    steps["after_stemming"] = list(tokens)

    # Step 5 – lemmatization (applied after stemming only if both selected,
    #           but typically used independently)
    if lemmatize and not stem:
        tokens = [_lemmatize(t) for t in tokens]
    steps["after_lemmatization"] = list(tokens)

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
    do_hyphen = st.checkbox("Hyphen Handling", value=True)
    do_lower = st.checkbox("Lowercase", value=True)
    do_sw = st.checkbox("Remove Stop Words", value=True)
    do_stem = st.checkbox("Stemming", value=False)
    do_lemma = st.checkbox("Lemmatization", value=False)
    if do_stem and do_lemma:
        st.caption("Both selected: stemming applied; lemmatization skipped.")

    st.header("3. Retrieval Technique")
    technique = st.selectbox("Method", ["TF-IDF / VSM", "BM25", "Boolean"])

    st.header("4. Result Settings")
    top_k = st.slider("Top-K results", 1, 20, 5)

    process_btn = st.button("Build Index", type="primary", use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE – parse & index on demand
# ═══════════════════════════════════════════════════════════════════════════════
if "corpus" not in st.session_state:
    st.session_state.corpus = {}
    st.session_state.doc_tokens = {}
    st.session_state.preproc_steps = {}
    st.session_state.index = {}
    st.session_state.tfidf_matrix = {}
    st.session_state.idf = {}
    st.session_state.indexed = False
    st.session_state.stem_vs_lemma = {}   # doc_name → {stem_tokens, lemma_tokens}

if uploaded_files and process_btn:
    corpus, doc_tokens, preproc_steps, stem_vs_lemma = {}, {}, {}, {}
    for f in uploaded_files:
        raw = f.read().decode("utf-8", errors="ignore")
        corpus[f.name] = raw
        tokens, steps = preprocess(raw, lower=do_lower, remove_sw=do_sw,
                                   stem=do_stem, lemmatize=do_lemma,
                                   handle_hyphens=do_hyphen)
        doc_tokens[f.name] = tokens
        preproc_steps[f.name] = steps

        # always compute both for comparison
        stem_toks, s_steps = preprocess(raw, lower=True, remove_sw=True,
                                        stem=True, lemmatize=False, handle_hyphens=True)
        lemma_toks, l_steps = preprocess(raw, lower=True, remove_sw=True,
                                         stem=False, lemmatize=True, handle_hyphens=True)
        stem_vs_lemma[f.name] = {
            "stem_tokens": stem_toks,
            "lemma_tokens": lemma_toks,
            "stem_after_sw": s_steps["after_stopword_removal"],
            "lemma_after_sw": l_steps["after_stopword_removal"],
        }

    st.session_state.corpus = corpus
    st.session_state.doc_tokens = doc_tokens
    st.session_state.preproc_steps = preproc_steps
    st.session_state.stem_vs_lemma = stem_vs_lemma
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
    st.subheader("Text Preprocessing Pipeline")
    if not st.session_state.indexed:
        st.info("Upload documents and click **Build Index** in the sidebar.")
    else:
        chosen_doc = st.selectbox("Select document", list(st.session_state.preproc_steps.keys()))
        steps = st.session_state.preproc_steps[chosen_doc]

        # ── Step-by-step pipeline ─────────────────────────────────────────────
        st.markdown("### Step-by-Step Pipeline")

        with st.expander("Step 1 — Tokenization (raw tokens)", expanded=True):
            st.write(steps["original_tokens"][:80])
            st.caption(f"Total raw tokens: {len(steps['original_tokens'])}")

        with st.expander("Step 2 — Hyphen Handling", expanded=True):
            before = [t for t in steps["original_tokens"] if "-" in t]
            after_hyph = steps["after_hyphen_handling"]
            if before:
                st.markdown("**Hyphenated tokens found (before):**")
                st.write(before[:20])
            else:
                st.write("No hyphenated tokens found in this document.")
            st.markdown("**After hyphen handling (first 80 tokens):**")
            st.write(after_hyph[:80])

        with st.expander("Step 3 — Lowercasing", expanded=True):
            st.write(steps["after_lowercase"][:80])

        with st.expander("Step 4 — Stop Word Removal", expanded=True):
            removed = [t for t in steps["after_lowercase"]
                       if t in STOP_WORDS]
            st.caption(f"Stop words removed: {len(removed)}  |  "
                       f"Tokens remaining: {len(steps['after_stopword_removal'])}")
            st.write(steps["after_stopword_removal"][:80])

        with st.expander("Step 5 — Stemming / Lemmatization", expanded=True):
            if do_stem:
                st.markdown("**After Stemming (Porter Stemmer):**")
                st.write(steps["after_stemming"][:80])
            elif do_lemma:
                st.markdown("**After Lemmatization:**")
                st.write(steps["after_lemmatization"][:80])
            else:
                st.info("Enable Stemming or Lemmatization in the sidebar to see output here.")

        with st.expander("Step 6 — Inverted Index (from final tokens)", expanded=False):
            idx = build_inverted_index({chosen_doc: steps["final_tokens"]})
            st.caption(f"Vocabulary size for this document: {len(idx)} unique terms")
            for term, postings in list(idx.items())[:40]:
                positions = postings[chosen_doc]
                st.write(f"**{term}** → positions {positions[:15]}"
                         f"{'…' if len(positions) > 15 else ''}")

        st.markdown("---")
        st.markdown(f"**Final token count:** {len(steps['final_tokens'])}  "
                    f"| **Unique terms:** {len(set(steps['final_tokens']))}")

        st.markdown("**Top-20 term frequencies**")
        freq = Counter(steps["final_tokens"]).most_common(20)
        st.bar_chart({t: c for t, c in freq})

        # ── Stemming vs Lemmatization Comparison ─────────────────────────────
        st.markdown("---")
        st.markdown("### Stemming vs Lemmatization Comparison")

        cmp = st.session_state.stem_vs_lemma[chosen_doc]
        stem_toks  = cmp["stem_tokens"]
        lemma_toks = cmp["lemma_tokens"]
        base_toks  = cmp["stem_after_sw"]   # tokens before either normalisation

        v_base  = len(set(base_toks))
        v_stem  = len(set(stem_toks))
        v_lemma = len(set(lemma_toks))
        stem_red  = round((1 - v_stem  / max(v_base, 1)) * 100, 1)
        lemma_red = round((1 - v_lemma / max(v_base, 1)) * 100, 1)

        m1, m2, m3 = st.columns(3)
        m1.metric("Base vocabulary", v_base)
        m2.metric("After stemming",  v_stem,  delta=f"-{stem_red}%",  delta_color="off")
        m3.metric("After lemmatization", v_lemma, delta=f"-{lemma_red}%", delta_color="off")

        # side-by-side token samples
        col_s, col_l = st.columns(2)
        with col_s:
            st.markdown("**Stemmed tokens (first 60)**")
            st.write(stem_toks[:60])
        with col_l:
            st.markdown("**Lemmatized tokens (first 60)**")
            st.write(lemma_toks[:60])

        # word-level diff table
        st.markdown("**Word-level comparison (where stemming ≠ lemmatization)**")
        diff_rows = []
        for orig in base_toks[:200]:
            s = _stem(orig)
            l = _lemmatize(orig)
            if s != l:
                diff_rows.append({"Original": orig, "Stemmed": s, "Lemmatized": l})
        seen, unique_rows = set(), []
        for r in diff_rows:
            key = r["Original"]
            if key not in seen:
                seen.add(key)
                unique_rows.append(r)
        if unique_rows:
            st.table(unique_rows[:20])
        else:
            st.write("No differences found for this document.")

        # conclusion
        st.markdown("#### Conclusion")
        if stem_red >= lemma_red + 3:
            verdict = (
                f"**Stemming** reduces the vocabulary more aggressively "
                f"({stem_red}% vs {lemma_red}%), which increases recall but risks "
                f"merging unrelated words into the same stem (over-stemming). "
                f"**Lemmatization** produces real dictionary words, preserving "
                f"linguistic accuracy at a smaller reduction ({lemma_red}%). "
                f"For this dataset, **lemmatization is recommended** when precision "
                f"matters; use stemming if higher recall is the priority."
            )
        else:
            verdict = (
                f"Both methods yield similar vocabulary reduction "
                f"(stemming: {stem_red}%, lemmatization: {lemma_red}%). "
                f"**Lemmatization is preferred** because it produces valid English words, "
                f"making the index more interpretable and precise without sacrificing recall."
            )
        st.info(verdict)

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
            term = (_stem(search_term.lower()) if do_stem
                    else _lemmatize(search_term.lower()) if do_lemma
                    else search_term.lower())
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
                q_tokens, _ = preprocess(query_raw, lower=do_lower, remove_sw=do_sw,
                                         stem=do_stem, lemmatize=do_lemma,
                                         handle_hyphens=do_hyphen)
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
