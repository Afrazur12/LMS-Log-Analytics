
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="LMS Research Analytics",
    page_icon="📊",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent / "Result"

STRATEGIES = ["Normal", "Range", "Hash"]

COLORS = {
    "Normal": "#94A3B8",
    "Range": "#22D3EE",
    "Hash": "#A78BFA"
}

QUERIES = [
    "Time-based",
    "Student-based",
    "Combined",
    "Engagement",
    "At-risk"
]

EXEC = "Execution Time (ms)"
PLAN = "Planning Time (ms)"

# ==========================================
# CUSTOM CSS DESIGN
# ==========================================

st.markdown("""
<style>

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    border-right: 1px solid rgba(148,163,184,.18);
}

[data-testid="stMetric"] {
    background: rgba(100,116,139,.09);
    border: 1px solid rgba(148,163,184,.23);
    border-radius: 15px;
    padding: 17px 18px;
    transition: border-color .2s, transform .2s;
}

[data-testid="stMetric"]:hover {
    border-color: #22D3EE;
    transform: translateY(-2px);
}

[data-testid="stMetricValue"] {
    font-size: clamp(1.25rem,2.2vw,2rem);
}

.hero {
    padding: 25px 30px;
    border-radius: 19px;
    background: linear-gradient(
        120deg,#102842,#172554 58%,#31245b
    );
    border: 1px solid #35496d;
    margin-bottom: 20px;
    color: #f8fafc;
}

.hero h1 {
    color: #f8fafc;
    font-size: clamp(1.5rem,3vw,2.4rem);
    line-height: 1.2;
    margin: 8px 0;
    padding: 0;
}

.hero p {
    color: #cbd5e1;
    margin: 0;
    font-size: .96rem;
}

.eyebrow {
    color: #67e8f9;
    font-size: .76rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# DATA LOADING
# ==========================================

@st.cache_data(show_spinner=False)
def read_csv(path, modified):

    return pd.read_csv(
        path,
        encoding="utf-8-sig"
    )


def load(name, columns, optional=False):

    path = ROOT / name

    if not path.is_file():

        if optional:
            return None

        st.error(f"Missing file: {path}")
        st.stop()

    try:

        df = read_csv(
            str(path),
            path.stat().st_mtime_ns
        )

        df.columns = df.columns.str.strip()

        missing = set(columns) - set(df.columns)

        if missing or df.empty:

            raise ValueError(
                f"Missing columns: {sorted(missing)}"
                if missing else "Empty CSV"
            )

        return df.copy()

    except Exception as exc:

        if optional:
            st.warning(f"Optional file {name}: {exc}")
            return None

        st.error(f"Could not read {name}: {exc}")
        st.stop()


def numbers(df, columns):

    for col in columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        )

    return df


# ==========================================
# LOAD ALL EXPERIMENTAL RESULTS
# ==========================================

bench = load(
    "full_benchmark_results.csv",
    [
        "Dataset Size",
        "Query Type",
        "Strategy",
        EXEC,
        PLAN,
        "Scanned Tables"
    ]
)

imports = load(
    "full_import_results.csv",
    [
        "Strategy",
        "Total Records",
        "Load Time (seconds)",
        "Index Time (seconds)"
    ]
)

maint = load(
    "full_maintenance_results.csv",
    [
        "Strategy",
        "VACUUM Time (ms)",
        "ANALYZE Time (ms)",
        "Storage Size (MiB)"
    ]
)

risk = load(
    "risk_benchmark_results.csv",
    [
        "Strategy",
        EXEC,
        PLAN,
        "Accuracy (%)",
        "Precision (%)",
        "Recall (%)",
        "F1-Score (%)",
        "Scanned Tables"
    ]
)

students = load(
    "student_risk_results.csv",
    [
        "Module",
        "Presentation",
        "Student ID",
        "Total Clicks",
        "Final Result",
        "Engagement",
        "Predicted Risk",
        "Actual Risk"
    ]
)

# Validate numeric columns

try:

    numbers(bench, [EXEC, PLAN])

    numbers(
        imports,
        [
            "Total Records",
            "Load Time (seconds)",
            "Index Time (seconds)"
        ]
    )

    numbers(
        maint,
        [
            "VACUUM Time (ms)",
            "ANALYZE Time (ms)",
            "Storage Size (MiB)"
        ]
    )

    numbers(
        risk,
        [
            EXEC,
            PLAN,
            "Accuracy (%)",
            "Precision (%)",
            "Recall (%)",
            "F1-Score (%)"
        ]
    )

    numbers(
        students,
        [
            "Student ID",
            "Total Clicks",
            "Predicted Risk",
            "Actual Risk"
        ]
    )

    for field in ["Actual Risk", "Predicted Risk"]:

        if not students[field].isin([0, 1]).all():

            raise ValueError(
                f"{field} must contain 0 or 1"
            )

    for frame, keys in [
        (bench, ["Query Type", "Strategy"]),
        (imports, ["Strategy"]),
        (maint, ["Strategy"]),
        (risk, ["Strategy"])
    ]:

        if frame.duplicated(keys).any():

            raise ValueError(
                f"Duplicate experiment rows for {keys}"
            )

        if set(frame["Strategy"]) != set(STRATEGIES):

            raise ValueError(
                "Expected Normal, Range and Hash"
            )

    if (
        set(bench["Query Type"]) != set(QUERIES[:-1])
        or len(bench) != 12
    ):

        raise ValueError(
            "Expected four full benchmark queries "
            "for each strategy"
        )

except (ValueError, TypeError) as exc:

    st.error(f"Invalid experimental CSV: {exc}")
    st.stop()


all_queries = pd.concat(
    [
        bench,
        risk.assign(**{"Query Type": "At-risk"})
    ],
    ignore_index=True
)


# ==========================================
# EVALUATION METRICS
# ==========================================

def metrics(actual, predicted):

    a = actual.astype(int)
    p = predicted.astype(int)

    tp = int(((a == 1) & (p == 1)).sum())
    tn = int(((a == 0) & (p == 0)).sum())
    fp = int(((a == 0) & (p == 1)).sum())
    fn = int(((a == 1) & (p == 0)).sum())

    def ratio(n, d):

        return 100 * n / d if d else 0.0

    scores = {

        "Accuracy": ratio(
            tp + tn,
            len(a)
        ),

        "Precision": ratio(
            tp,
            tp + fp
        ),

        "Recall": ratio(
            tp,
            tp + fn
        ),

        "F1-Score": ratio(
            2 * tp,
            2 * tp + fp + fn
        )
    }

    return scores, (tn, fp, fn, tp)


# ==========================================
# REUSABLE CHART FUNCTIONS
# ==========================================

def show(fig, key, height=350):

    fig.update_layout(

        height=height,

        margin=dict(
            l=15,
            r=20,
            t=40,
            b=25
        ),

        font=dict(color="#e2e8f0"),

        paper_bgcolor="rgba(0,0,0,0)",

        plot_bgcolor="rgba(0,0,0,0)",

        template="plotly_dark",

        legend_title_text="",

        legend=dict(
            orientation="h",
            y=1.12
        )
    )

    fig.update_xaxes(
        gridcolor="rgba(148,163,184,.12)"
    )

    fig.update_yaxes(
        gridcolor="rgba(148,163,184,.12)"
    )

    st.plotly_chart(

        fig,

        theme=None,

        width="stretch",

        key=key,

        config={
            "displaylogo": False,
            "scrollZoom": False,

            "toImageButtonOptions": {
                "format": "png",
                "filename": key,
                "scale": 2
            }
        }
    )


def bars(df, column, key, title=None):

    fig = px.bar(

        df,

        x="Strategy",

        y=column,

        color="Strategy",

        text_auto=".3f",

        color_discrete_map=COLORS,

        category_orders={
            "Strategy": STRATEGIES
        },

        title=title
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        showlegend=False
    )

    fig.update_yaxes(
        range=[
            0,
            max(float(df[column].max()) * 1.2, .01)
        ]
    )

    show(fig, key)


def table(df):

    st.dataframe(
        df,
        hide_index=True,
        width="stretch"
    )


def download(df, name, key):

    st.download_button(

        "Download CSV",

        df.to_csv(index=False).encode("utf-8"),

        name,

        "text/csv",

        key=key
    )


# ==========================================
# STUDENT FILTER FUNCTION
# ==========================================

def filter_students(prefix):

    c1, c2, c3, c4 = st.columns(4)

    module = c1.selectbox(

        "Module",

        ["All"] + sorted(
            students["Module"].astype(str).unique()
        ),

        key=prefix + "mod"
    )

    df = students.copy()

    if module != "All":

        df = df[
            df["Module"].astype(str) == module
        ]

    pres = c2.selectbox(

        "Presentation",

        ["All"] + sorted(
            df["Presentation"].astype(str).unique()
        ),

        key=prefix + "pres"
    )

    if pres != "All":

        df = df[
            df["Presentation"].astype(str) == pres
        ]

    level = c3.selectbox(

        "Recorded Risk",

        [
            "All",
            "At-risk",
            "Not at-risk"
        ],

        key=prefix + "risk"
    )

    if level != "All":

        df = df[
            df["Predicted Risk"]
            == int(level == "At-risk")
        ]

    search = c4.text_input(

        "Student ID",

        placeholder="Search exact ID",

        key=prefix + "id"

    ).strip()

    if search:

        df = df[
            df["Student ID"].astype(str) == search
        ]

    return df.copy()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("### ◈ LMS ANALYTICS")

    st.caption("TEAM 11 / DBMS RESEARCH")

    page = st.radio(

        "Navigation",

        [
            "Overview",
            "Query lab",
            "Scalability",
            "Loading & maintenance",
            "Student engagement",
            "Risk detection"
        ],

        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("**Experimental Environment**")

    st.caption(
        "PostgreSQL 17 · OULAD Dataset"
    )

    st.caption(
        "3 Strategies · 5 Query Trials"
    )

    st.caption(
        "Source: Local experimental CSV files"
    )

    if st.button(
        "Refresh Results",
        width="stretch"
    ):

        st.cache_data.clear()
        st.rerun()


# ==========================================
# DASHBOARD HEADER
# ==========================================

st.markdown(f"""
<div class="hero">

<div class="eyebrow">
Team 11 / Research Dashboard
</div>

<h1>{page}</h1>

<p>
Partitioning Strategies for LMS Log Analytics
&nbsp; · &nbsp; PostgreSQL × OULAD
</p>

</div>
""", unsafe_allow_html=True)


# ==========================================
# PAGE 1: PROJECT OVERVIEW
# ==========================================

if page == "Overview":

    winner = risk.loc[risk[EXEC].idxmin()]

    normal = float(
        risk.loc[
            risk.Strategy == "Normal",
            EXEC
        ].iloc[0]
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(

        "Source Activity Rows",

        f"{int(imports['Total Records'].iloc[0]):,}"
    )

    c2.metric(

        "Eligible Enrollments",

        f"{len(students):,}"
    )

    c3.metric(

        "Fastest At-risk Query",

        f"{winner[EXEC]:,.2f} ms",

        str(winner.Strategy),

        delta_color="off"
    )

    c4.metric(

        "At-risk Time Saved",

        f"{100 * (1 - winner[EXEC] / normal):.2f}%",

        "vs Normal",

        delta_color="off"
    )

    st.subheader("Workload Performance")

    st.caption(
        "Median execution time of five runs. "
        "Logarithmic scale is used."
    )

    fig = px.bar(

        all_queries,

        x="Query Type",

        y=EXEC,

        color="Strategy",

        barmode="group",

        log_y=True,

        color_discrete_map=COLORS,

        category_orders={
            "Strategy": STRATEGIES,
            "Query Type": QUERIES
        },

        hover_data=[PLAN]
    )

    show(fig, "overview_queries", 410)

    a, b = st.columns([1.25, 1])

    with a:

        st.subheader("Fastest Strategy by Query")

        win = all_queries.loc[

            all_queries.groupby("Query Type")[
                EXEC
            ].idxmin(),

            [
                "Query Type",
                "Strategy",
                EXEC
            ]
        ]

        win = (
            win.set_index("Query Type")
            .reindex(QUERIES)
            .reset_index()
        )

        table(win.round(4))

    with b:

        st.subheader("Student Risk Distribution")

        counts = (

            students["Predicted Risk"]

            .map({
                0: "Not at-risk",
                1: "At-risk"
            })

            .value_counts()

            .rename_axis("Risk")

            .reset_index(name="Enrollments")
        )

        fig = px.pie(

            counts,

            names="Risk",

            values="Enrollments",

            hole=.65,

            color="Risk",

            color_discrete_map={
                "Not at-risk": "#22D3EE",
                "At-risk": "#FB7185"
            }
        )

        fig.update_traces(
            textinfo="percent+label"
        )

        show(fig, "overview_risk", 300)

    st.info(
        "Partitioning improves several measured "
        "query workloads. Normal is faster for "
        "loading and routine maintenance. "
        "Hash and Range are close on engagement "
        "and at-risk queries."
    )


# ==========================================
# PAGE 2: QUERY PERFORMANCE LAB
# ==========================================

elif page == "Query lab":

    c1, c2 = st.columns([2, 1])

    query = c1.selectbox(
        "Query Workload",
        QUERIES
    )

    metric = c2.radio(
        "Timing Metric",
        [EXEC, PLAN],
        horizontal=True
    )

    df = all_queries[
        all_queries["Query Type"] == query
    ].copy()

    winner = df.loc[df[metric].idxmin()]

    normal = float(
        df.loc[
            df.Strategy == "Normal",
            metric
        ].iloc[0]
    )

    a, b, c = st.columns(3)

    a.metric(
        "Fastest Strategy",
        winner.Strategy
    )

    b.metric(
        metric,
        f"{winner[metric]:,.4f}"
    )

    c.metric(

        "Time Reduction vs Normal",

        f"{100 * (1 - winner[metric] / normal):.2f}%"
    )

    a, b = st.columns(2)

    with a:

        st.subheader("Timing Comparison")

        bars(
            df,
            metric,
            "query_timing"
        )

    with b:

        st.subheader("Partition Scanning")

        df["Relations scanned"] = (

            df["Scanned Tables"]

            .fillna("")

            .map(
                lambda s: len([
                    x for x in str(s).split(",")
                    if x.strip()
                ])
            )
        )

        bars(
            df,
            "Relations scanned",
            "query_scans"
        )

    st.subheader("Detailed Query Results")

    table(

        df[
            [
                "Strategy",
                EXEC,
                PLAN,
                "Scanned Tables"
            ]
        ].round(4)
    )

    download(
        df,
        "selected_query.csv",
        "query_download"
    )

    if query in ["Engagement", "At-risk"]:

        st.caption(
            "Range and Hash have close execution "
            "medians in this dataset."
        )


# ==========================================
# PAGE 3: SCALABILITY ANALYSIS
# ==========================================

elif page == "Scalability":

    scale = load(

        "scale_benchmark_results.csv",

        [
            "Dataset Size",
            "Query Type",
            "Strategy",
            EXEC
        ],

        optional=True
    )

    if scale is None:

        st.info(
            "Scale benchmark CSV is unavailable."
        )

    else:

        query = st.selectbox(

            "Query Workload",

            QUERIES[:-1],

            key="scale_query"
        )

        selected = st.multiselect(

            "Select Strategies",

            STRATEGIES,

            default=STRATEGIES
        )

        log = st.toggle(
            "Logarithmic Time Axis",
            value=True
        )

        cols = [
            "Dataset Size",
            "Query Type",
            "Strategy",
            EXEC
        ]

        df = pd.concat(

            [
                scale[cols],
                bench[cols]
            ],

            ignore_index=True
        )

        df["Dataset Size"] = pd.to_numeric(

            df["Dataset Size"]

            .astype(str)

            .str.replace(",", "", regex=False),

            errors="coerce"
        )

        df[EXEC] = pd.to_numeric(
            df[EXEC],
            errors="coerce"
        )

        df = df.dropna(
            subset=["Dataset Size", EXEC]
        )

        df = df[

            (df["Query Type"] == query)

            & df.Strategy.isin(selected)

        ].sort_values("Dataset Size")

        if df.empty:

            st.info(
                "Select at least one strategy."
            )

        else:

            fig = px.line(

                df,

                x="Dataset Size",

                y=EXEC,

                color="Strategy",

                markers=True,

                log_x=True,

                log_y=log,

                color_discrete_map=COLORS,

                category_orders={
                    "Strategy": STRATEGIES
                }
            )

            fig.update_xaxes(

                tickvals=[
                    100000,
                    1000000,
                    10655280
                ],

                ticktext=[
                    "100K",
                    "1M",
                    "10.65M"
                ]
            )

            show(fig, "scale_chart", 430)

            table(df.round(4))

            download(
                df,
                "scalability.csv",
                "scale_download"
            )

        st.warning(
            "Earlier smaller experiments used C Drive "
            "and full tables used E Drive. "
            "Storage differences may affect results."
        )


# ==========================================
# PAGE 4: LOADING AND MAINTENANCE
# ==========================================

elif page == "Loading & maintenance":

    tab1, tab2 = st.tabs(
        [
            "Ingestion & Indexing",
            "Routine Maintenance"
        ]
    )

    with tab1:

        a, b = st.columns(2)

        with a:

            st.subheader("Data Loading Time")

            bars(
                imports,
                "Load Time (seconds)",
                "load_chart"
            )

        with b:

            st.subheader("Index Creation Time")

            bars(
                imports,
                "Index Time (seconds)",
                "index_chart"
            )

        table(imports.round(4))

        download(
            imports,
            "full_import_results.csv",
            "import_download"
        )

        st.caption(
            "One observed import per strategy. "
            "Load time excludes the later commit."
        )

    with tab2:

        a, b = st.columns(2)

        with a:

            st.subheader("VACUUM Time")

            bars(
                maint,
                "VACUUM Time (ms)",
                "vacuum_chart"
            )

        with b:

            st.subheader("ANALYZE Time")

            bars(
                maint,
                "ANALYZE Time (ms)",
                "analyze_chart"
            )

        st.subheader("Storage Footprint")

        bars(
            maint,
            "Storage Size (MiB)",
            "storage_chart"
        )

        table(maint.round(4))

        download(
            maint,
            "full_maintenance_results.csv",
            "maintenance_download"
        )

        st.caption(
            "Routine maintenance on unchanged data, "
            "not a heavy update or delete workload."
        )


# ==========================================
# PAGE 5: STUDENT ENGAGEMENT
# ==========================================

elif page == "Student engagement":

    st.caption(
        "First 30 Days of Course Activity"
    )

    df = filter_students("eng_")

    a, b, c = st.columns(3)

    a.metric(
        "Enrollments",
        f"{len(df):,}"
    )

    b.metric(

        "Total Clicks",

        f"{int(df['Total Clicks'].sum()):,}"
    )

    c.metric(

        "Recorded At-risk",

        f"{int(df['Predicted Risk'].sum()):,}"
    )

    if df.empty:

        st.info(
            "No enrollments match your filters."
        )

    else:

        a, b = st.columns(2)

        with a:

            st.subheader("Engagement Distribution")

            counts = (

                df.Engagement

                .value_counts()

                .rename_axis("Engagement")

                .reset_index(name="Enrollments")
            )

            fig = px.pie(

                counts,

                names="Engagement",

                values="Enrollments",

                hole=.62,

                color="Engagement",

                color_discrete_map={

                    "Low": "#FB7185",

                    "Medium": "#FBBF24",

                    "High": "#22D3EE"
                }
            )

            show(fig, "engagement_donut")

        with b:

            st.subheader("Academic Outcomes")

            counts = (

                df["Final Result"]

                .value_counts()

                .rename_axis("Final Result")

                .reset_index(name="Enrollments")
            )

            fig = px.bar(

                counts,

                x="Final Result",

                y="Enrollments",

                color="Final Result",

                text_auto=True,

                color_discrete_map={

                    "Pass": "#22D3EE",

                    "Distinction": "#34D399",

                    "Fail": "#FB7185",

                    "Withdrawn": "#A78BFA"
                }
            )

            fig.update_layout(
                showlegend=False
            )

            show(fig, "academic_outcomes")

        st.subheader("Enrollment Explorer")

        table(df)

        download(

            df,

            "filtered_enrollments.csv",

            "eng_download"
        )


# ==========================================
# PAGE 6: AT-RISK STUDENT DETECTION
# ==========================================

elif page == "Risk detection":

    st.subheader(
        "Database Performance — Fixed 30-Click Rule"
    )

    a, b = st.columns(2)

    with a:

        bars(
            risk,
            EXEC,
            "risk_query_chart"
        )

    with b:

        selected = st.selectbox(

            "Select Partitioning Strategy",

            STRATEGIES,

            index=2
        )

        row = risk.loc[
            risk.Strategy == selected
        ].iloc[0]

        st.metric(

            "Median Execution Time",

            f"{row[EXEC]:,.3f} ms"
        )

        st.metric(

            "Reported Accuracy",

            f"{row['Accuracy (%)']:.2f}%"
        )

        st.metric(

            "Reported Recall",

            f"{row['Recall (%)']:.2f}%"
        )

    table(

        risk[
            [
                "Strategy",
                EXEC,
                PLAN,
                "Accuracy (%)",
                "Precision (%)",
                "Recall (%)",
                "F1-Score (%)"
            ]
        ].round(4)
    )

    download(
        risk,
        "risk_benchmark_results.csv",
        "risk_bench_download"
    )

    st.divider()

    # Interactive threshold simulator

    st.subheader(
        "Interactive Risk Threshold Simulator"
    )

    st.caption(
        "Offline calculation using saved first-30-day "
        "click counts. This is not a new SQL benchmark "
        "or independently validated model."
    )

    threshold = st.slider(

        "Flag Enrollment When Clicks Are Below",

        min_value=0,

        max_value=300,

        value=30,

        step=1
    )

    df = filter_students("sim_")

    if df.empty:

        st.info("No matching enrollments.")

    else:

        df["Simulated Risk"] = (

            df["Total Clicks"] < threshold

        ).astype(int)

        scores, (tn, fp, fn, tp) = metrics(

            df["Actual Risk"],

            df["Simulated Risk"]
        )

        cols = st.columns(4)

        for col, (name, value) in zip(
            cols,
            scores.items()
        ):

            col.metric(
                name,
                f"{value:.2f}%"
            )

        a, b = st.columns(2)

        # Confusion matrix

        with a:

            st.subheader("Confusion Matrix")

            fig = go.Figure(

                go.Heatmap(

                    z=[
                        [tn, fp],
                        [fn, tp]
                    ],

                    x=[
                        "Not at-risk",
                        "At-risk"
                    ],

                    y=[
                        "Not at-risk",
                        "At-risk"
                    ],

                    text=[
                        [str(tn), str(fp)],
                        [str(fn), str(tp)]
                    ],

                    texttemplate="%{text}",

                    colorscale="Blues",

                    showscale=False,

                    hovertemplate=(
                        "Actual: %{y}<br>"
                        "Predicted: %{x}<br>"
                        "Enrollments: %{z}"
                        "<extra></extra>"
                    )
                )
            )

            fig.update_xaxes(
                title="Predicted"
            )

            fig.update_yaxes(
                title="Actual",
                autorange="reversed"
            )

            show(
                fig,
                "confusion_matrix",
                330
            )

        # Evaluation metrics chart

        with b:

            st.subheader("Classification Metrics")

            chart = pd.DataFrame({

                "Metric": list(scores),

                "Percent": list(scores.values())
            })

            fig = px.bar(

                chart,

                x="Metric",

                y="Percent",

                text_auto=".2f",

                color_discrete_sequence=[
                    "#22D3EE"
                ]
            )

            fig.update_yaxes(
                range=[0, 110]
            )

            show(
                fig,
                "risk_metrics",
                330
            )

        a, b, c = st.columns(3)

        a.metric(
            "Simulated At-risk",
            f"{tp + fp:,}"
        )

        b.metric(
            "Actual At-risk",
            f"{tp + fn:,}"
        )

        c.metric(
            "Missed At-risk",
            f"{fn:,}"
        )

        st.caption(
            "Metrics use the selected cohort. "
            "Undefined precision or recall is shown "
            "as 0%. Recorded risk filters use the "
            "original 30-click predictions."
        )

        flagged = df[
            df["Simulated Risk"] == 1
        ]

        st.subheader(
            "Simulated At-risk Enrollments"
        )

        table(flagged)

        download(

            flagged,

            "simulated_at_risk.csv",

            "sim_download"
        )

    st.warning(
        "The original 30-click rule has low recall. "
        "This dashboard is a research demonstration, "
        "not a validated student intervention system. "
        "Threshold optimization requires independent "
        "validation."
    )


# ==========================================
# DASHBOARD FOOTER
# ==========================================

st.divider()

st.caption(
    "TEAM 11 | DBMS Research Project | "
    "PostgreSQL | OULAD | LMS Analytics"
)
