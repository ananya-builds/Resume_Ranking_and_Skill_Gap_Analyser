# Importing dependencies

import streamlit as st
import fitz
import spacy
from spacy.pipeline import EntityRuler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Some dataset

skill_pattern_path = "jz_skill_patterns.jsonl"

custom_patterns = [
    {"label":"SKILL", "pattern":[{"LOWER":"c"},{"TEXT":"#"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"SSRS"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"hard"},{"LOWER":"-","OP":"?"},{"LOWER":"working"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"people"},{"LOWER":"-","OP":"?"},{"LOWER":"oriented"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"friendly"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"patient"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"fast"},{"LOWER":"learner"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"microsoft"},{"LOWER":"visual"},{"LOWER":"studio"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"VB.NET"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"T"},{"LOWER":"-"},{"TEXT":"SQL"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"ODBC"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"SQL"},{"LOWER":"reporting"},{"LOWER":"services"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"microsoft"},{"LOWER":"access"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"web"},{"LOWER":"services"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"ADO"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"ADO.NET"}]},
    {"label":"SKILL", "pattern":[{"TEXT":".NET"},{"LOWER":"framework"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"IIS"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"TCP"},{"LOWER":"/"},{"TEXT":"IP"},{"LOWER":"socket"},{"LOWER":"communications"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"FTP"},{"LOWER":"/"},{"TEXT":"SFTP"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"data"},{"LOWER":"encryption"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"A"},{"LOWER":"/"},{"TEXT":"B"},{"LOWER":"testing"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"usability"},{"LOWER":"studies"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"performance"},{"LOWER":"tuning"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"HIPAA"},{"LOWER":"compliance"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"windows"},{"LOWER":"server"},{"TEXT":"OS"},{"LOWER":"management"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"microsoft"},{"TEXT":"SQL"},{"LOWER":"server"},{"LOWER":"management"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"mac"},{"TEXT":"OS"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"windows"},{"TEXT":"XP"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"data"},{"LOWER":"structures"},{"LOWER":"and"},{"LOWER":"algorithms"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"systems"},{"LOWER":"architecture"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"netbeans"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"apache"},{"LOWER":"hadoop"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"microsoft"},{"LOWER":"powershell"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"LAMP"},{"LOWER":"stack"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"spring"},{"LOWER":"framework"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"PL"},{"LOWER":"/", "OP":"?"},{"LOWER":"0"},{"LOWER":"compiler","OP":"?"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"PL/0"},{"LOWER":"compiler","OP":"?"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"top"},{"LOWER":"-"},{"LOWER":"down"},{"LOWER":"parsing"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"unix"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"visual"},{"TEXT":"C++"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"PL"},{"LOWER":"/","OP":"?"},{"TEXT":"SQL","OP":"?"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"ms"},{"LOWER":"access"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"ms"},{"LOWER":"office"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"ms"},{"LOWER":"project"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"android"},{"LOWER":"mobile","OP":"?"},{"LOWER":"development"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"mobile"},{"LOWER":"development"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"MIPS"},{"LOWER":"assembly"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"object"},{"LOWER":"-","OP":"?"},{"LOWER":"oriented"},{"LOWER":"programming"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"twitter"},{"TEXT":"API"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"asp"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"XHTML"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"cold"},{"LOWER":"fusion"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"vbscript"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"microsoft"},{"LOWER":"windows"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"micromedia"},{"LOWER":"flash"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"pagemaker"}]},
    {"label":"SKILL", "pattern":[{"TEXT":"SAP"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"glassfish"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"dreamweaver"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"ultraedit"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"rational"},{"LOWER":"rose"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"photoshop"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"novell"}]},
    {"label":"SKILL", "pattern":[{"LOWER":"agile"},{"LOWER":"development"}]},

]


excluded_skills = {"software", "engineering","software engineering","server","support",
"business","design","documentation","computer science","computer engineering","database",
"databases","encryption","testing","color vision","languages","commerce","spring","collaboration",
"data structures","data structure","algorithms","algorithm","virtual memory","syntax","android",
"help desk","libraries","library","twitter","shell","histogram","api","operating systems",
"communications","security","systems management","framework"}


skill_map={
    "ml" : "machine learning",
    "dl" : "deep learning",
    "ds" : "data science",
    "nlp" : "natural language processing",
    "cv" : "computer vision",
    "sklearn":"scikit-learn",
    "js" : "javascript",
    "ts" : "typescript",
    "react.js" : "react",
    "reactjs" : "react",
    "nodejs" : "node.js",
    "node": "node.js",
    "aws":"amazon web services",
    "gcp" : "google cloud platform",
    "postgres" : "postgresql",
    "mongo" : "mongodb",
    "swe": "software engineering",
    "sde" : "software development engineer",
    "windows":"windows xp",
    "pl/0" : "pl/0 compiler",
    "oop":"object-oriented programming",
    "mobile":"android mobile development",
    "ms access" : "microsoft access",
    "ms office" : "microsoft office",
    "ms project" : "microsoft project",
    "visual studio" : "microsoft visual studio",
    "ssrs" : "sql reporting services",

}

# Cached resources

@st.cache_resource
def load_nlp_pipeline():
    nlp = spacy.load("en_core_web_sm")
    ruler = nlp.add_pipe("entity_ruler", before="ner", config={"phrase_matcher_attr":"LOWER"})
    try:
        ruler.from_disk(skill_pattern_path)
    except FileNotFoundError:
        st.warning(
            f"'{skill_pattern_path}' not found."
            "Base skill set won't be loaded, only custom patterns will be applied."
        )
    ruler.add_patterns(custom_patterns)
    return nlp


# Text extraction

def txt_extract(file_bytes):
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()

    if not text.strip():
        print(f"No extractable text found in {file_bytes}")
        return ""
    text = " ".join(text.split())
    return text

# Text preprocessing

def preprocess_txt(text, nlp):
    doc = nlp(text)
    filtered_words = []
    for token in doc:
        if token.is_stop or token.is_space:
            continue
        elif token.is_punct and token.text not in ["+","-","#"]:
            continue
        else:
            lemma_word = token.lemma_.lower().strip()
            if lemma_word:
                filtered_words.append(lemma_word)
    preprocessed_text = " ".join(filtered_words)
    return preprocessed_text


# Skill extraction

def skill_extract (doc):
    skills_found = {}
    for ent in doc.ents:
        if ent.label_ == "SKILL":
            key = ent.text.lower().strip()
            if key not in excluded_skills and key not in skills_found:
                skills_found[key] = ent.text.strip()
    return skills_found

# Apply synonym map

def apply_map (skills_found, skill_map):
    normalized={}
    for key,value in skills_found.items():
        canonical = skill_map.get(key,key)
        if canonical not in normalized:
            normalized[canonical] = skill_map.get(key,value)
    return normalized

# Computing similarity scores

def similarity_score (jd_text, resume_text):
    corpus = [jd_text] + resume_text
    vector = TfidfVectorizer()
    tfidf_matrix = vector.fit_transform(corpus)
    jd_vector = tfidf_matrix[0:1]
    resume_vector = tfidf_matrix[1:]
    similarity = cosine_similarity(jd_vector, resume_vector)[0]
    return similarity

# Streamlit UI

st.set_page_config(page_title="Resume Ranker & Skill Gap Analyser", layout="wide")
st.title("Resume Ranker & Skill Gap Analyser")
st.caption(
    "Upload a job description and one or more resumes (PDF). "
    "Resumes are ranked primarily by skill match %, with TF-IDF similarity shown as secondary context."
    )

with st.sidebar:
    st.header("Upload files")
    jd_file = st.file_uploader("Job Description (PDF)", type=["pdf"])
    resume_files = st.file_uploader(
        "Resumes (PDF) - upload one or more", type=["pdf"], accept_multiple_files = True
    )
    run_button = st.button("Run Analysis", type="primary", use_container_width=True)

if run_button:
    if not jd_file:
        st.error("Please upload a Job Description PDF.")
        st.stop()
    if not resume_files:
        st.error("Please upload at least one resume PDF.")
        st.stop()

    nlp = load_nlp_pipeline()

    with st.spinner("Extracting and analyzing documents..."):

        # JD processing
        jd_raw_text = txt_extract(jd_file.read())
        if not jd_raw_text:
            st.error("Could not extract text from the Job Description PDF.")
            st.stop()

        jd_clean_text = preprocess_txt(jd_raw_text, nlp)
        jd_doc = nlp(jd_raw_text)
        jd_skills = skill_extract(jd_doc)
        jd_norm_skills = apply_map(jd_skills, skill_map)

        # Resume processing
        loaded_files, resume_clean_text, resume_norm_skills = [],[],[]
        skipped_files=[]

        for f in resume_files:
            raw_text = txt_extract(f.read())
            if not raw_text:
                skipped_files.append(f.name)
                continue
            loaded_files.append(f.name)
            resume_clean_text.append(preprocess_txt(raw_text, nlp))
            r_doc = nlp(raw_text)
            r_skills = skill_extract(r_doc)
            resume_norm_skills.append(apply_map(r_skills, skill_map))

        if skipped_files:
            st.warning(f"No extractable text found in {', '.join(skipped_files)} - these were skipped.")

        if not loaded_files:
            st.error("None of the uploaded resumes had extractable text.")
            st.stop()


        similarity_scores = similarity_score(jd_clean_text, resume_clean_text)


        jd_skill_set = set(jd_norm_skills.keys())
        results = []

        for name, sim_score, sr_norm_skills in zip(loaded_files, similarity_scores, resume_norm_skills):
            sr_skill_set = set(sr_norm_skills.keys())
            matched = sorted(jd_norm_skills[k] for k in (jd_skill_set & sr_skill_set))
            missing = sorted(jd_norm_skills[k] for k in (jd_skill_set - sr_skill_set))

            total_required = len(jd_skill_set)
            if total_required:
                match_pct = round((len(matched)/ total_required) * 100,1)
            else:
                match_pct = 0.0

            results.append({
                "resume": name,
                "skill_match_pct": match_pct,
                "similarity_score": round(float(sim_score), 4),
                "matched_skills": matched,
                "missing_skills": missing
            })


        results.sort(key=lambda r: (r["skill_match_pct"], r["similarity_score"]), reverse=True)

    st.success(f"Analysis complete - {len(results)} resume(s) ranked against the JD.")


    st.subheader("Ranking")
    table_data = [
        {
            "Rank":i+1,
            "Resume":r["resume"],
            "Skill Match %": r["skill_match_pct"],
            "Similarity Score": r["similarity_score"]
        }
        for i,r in enumerate(results)
    ]

    st.dataframe(table_data, use_container_width=True, hide_index=True)


    st.subheader("Details per resume")
    for i , r in enumerate(results):
        with st.expander(f"#{i+1} - {r['resume']} | {r['skill_match_pct']}% skill match | similarity {r['similarity_score']}"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Matched Skills**")
                if r["matched_skills"]:
                    st.write(", ".join(r["matched_skills"]))
                else:
                    st.write("_None_")

            with col2:
                st.markdown("**Missing Skills**")
                if r["missing_skills"]:
                    st.write(", ".join(r["missing_skills"]))
                else:
                    st.write("_None - full skill match!_")

    st.caption(
        f"JD required skills ({len(jd_skill_set)} total):"
        + ", ".join(sorted(jd_norm_skills.values()))
    )
else:
    st.info("Upload a JD and one or more resumes in the sidebar, then click **Run Analysis**.")
                