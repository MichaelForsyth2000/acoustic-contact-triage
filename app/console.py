"""The operator screen.

    streamlit run app/console.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

from acoustic_triage.data import RAW
from acoustic_triage.features import RATE, load_clip
from acoustic_triage.pictures import clip_picture
from acoustic_triage.reports import spoken
from acoustic_triage.watch import KINDS, WATCH, load_reviews, save_review, was_right

SEA = LinearSegmentedColormap.from_list("sea", ["#05191e", "#0f4a4d", "#3f9c86", "#86d6ae", "#fdf6cf"])

st.set_page_config("Acoustic contact triage", layout="wide")
st.html("""<style>
.block-container {padding-top: 3rem; max-width: 1500px}
.bar {display: grid; grid-template-columns: 9.5em 1fr 3em; gap: 10px; align-items: center; margin: 5px 0}
.bar i {display: block; height: 14px; background: #33666a}
.bar.listed i {background: #86d6ae}
[data-testid="stBaseButton-primaryFormSubmit"] p {color: #05191e; font-weight: 600}
.source {color: #a5c9bf; font-size: .85em}
</style>""")


@st.cache_data
def load_watch(saved_at):
    return json.loads(WATCH.read_text())


@st.cache_data
def picture(clip, tall):
    level = clip_picture(load_clip(RAW / clip)).astype(float)
    fig, ax = plt.subplots(figsize=(9, 3.2) if tall else (3, 1.5), facecolor="#05191e")
    ax.imshow(level, origin="lower", aspect="auto", cmap=SEA, vmin=np.percentile(level, 20), vmax=np.percentile(level, 99.7), extent=[0, 5, 0, 92])
    ax.set_yticks([0, 23, 46, 69, 92], ["20 Hz", "100 Hz", "500 Hz", "2.5 kHz", "12.5 kHz"])
    ax.tick_params(colors="#a5c9bf", labelsize=8, length=0)
    ax.spines[:].set_visible(False)
    if tall:
        ax.set_xlabel("seconds", color="#a5c9bf", fontsize=8)
    else:
        ax.set_axis_off()
    fig.tight_layout(pad=0.3)
    plt.close(fig)
    return fig


@st.cache_data
def sound(clip):
    wave = load_clip(RAW / clip)
    return wave / (abs(wave).max() + 1e-9) * 0.8  # ships can be very faint, so play every clip equally loud


if not WATCH.exists():
    st.error("There is no watch to show yet. Run: python3 scripts/build_watch.py")
    st.stop()
watch = sorted(load_watch(WATCH.stat().st_mtime), key=lambda r: -r["evidence"]["queue"]["risk_score"])
reviews = load_reviews()
done = [r for r in watch if r["contact"] in reviews]
waiting = [r for r in watch if r["contact"] not in reviews]

st.title("Acoustic contact triage")
st.caption("A replay of real underwater recordings. The system suggests and explains. A person decides.")
left, right = st.columns([1, 1.5], gap="large")

with left:
    counts = {"Waiting": len(waiting), "Reviewed": len(done)}
    show = st.segmented_control("Queue", list(counts), default="Waiting", format_func=lambda name: f"{name} ({counts[name]})")
    if done:
        mine = [was_right(reviews[r["contact"]], r["really"]) for r in done]
        system = [was_right(r["decision"]["call"], r["really"]) for r in done]
        a, b = st.columns(2)
        a.metric("You were right", f"{mine.count(True)} of {len(done)}")
        b.metric("Suggestion was right", f"{system.count(True)} of {len(done)}", help="'Not sure' counts as not right.")
    rows = done if show == "Reviewed" else waiting
    if not rows:
        st.info("Nothing has been reviewed yet." if show == "Reviewed" else "The queue is empty. Every contact has been reviewed.")
        st.stop()
    st.caption("Riskiest first: where the suggestion is most likely to be wrong.")
    picked = st.dataframe(
        [{"Contact": r["name"], "Suggested": r["decision"]["call"], "Risk": r["evidence"]["queue"]["risk_score"],
          "Next step": r["decision"]["action"].replace("accept the automatic answer", "accept")} for r in rows],
        column_config={"Contact": st.column_config.Column(width=60),
                       "Risk": st.column_config.ProgressColumn(format="%d", min_value=0, max_value=100, width=90)},
        hide_index=True, on_select="rerun", selection_mode="single-row", height=560, key=f"queue {show} {len(done)}",
    )
    chosen = picked.selection.rows
    contact = rows[chosen[0] if chosen else 0]


def outcome(r):
    """What it really was, next to what the operator and the system said."""
    words = {True: "right", False: "wrong", None: "undecided"}
    mine, system = reviews[r["contact"]], r["decision"]["call"]
    return (f"{r['name']} was **{spoken(r['really'])}**. You said {mine} ({words[was_right(mine, r['really'])]}). "
            f"The system said {system} ({words[was_right(system, r['really'])]}).")


given = contact["evidence"]
with right:
    last = next((r for r in done if r["contact"] == st.session_state.get("last")), None)
    if last and last is not contact:
        st.container(border=True).markdown(outcome(last))
    st.subheader(f"{contact['name']}: {contact['decision']['call']}")
    st.write(f"Confidence **{contact['decision']['confidence']}**. Next step: **{contact['decision']['action']}**.")
    st.pyplot(picture(contact["clip"], tall=True), width="stretch")
    st.audio(sound(contact["clip"]), sample_rate=RATE)

    if contact in done:
        st.container(border=True).markdown(outcome(contact))
    else:
        with st.form(f"review {contact['contact']}", border=False):
            answer = st.pills("What do you hear?", [*KINDS, "not sure"])
            if st.form_submit_button("Save my answer", type="primary"):
                if answer:
                    save_review(contact["contact"], answer, contact["decision"]["call"])
                    st.session_state["last"] = contact["contact"]
                    st.rerun()
                st.warning("Pick an answer first.")

    why, similar = st.columns(2, gap="large")
    with why:
        st.markdown("#### What the classifier thinks")
        listed = [] if given["shortlist"] == "empty" else given["shortlist"]
        st.html("".join(
            f'<div class="bar {"listed" if kind in listed else ""}"><span>{kind}</span><i style="width:{max(n, 1)}%"></i><b>{n}%</b></div>'
            for kind, n in sorted(given["classifier"].items(), key=lambda item: -item[1])))
        st.caption("Bright bars are on the short list.")
        familiar = given["familiarity"]
        flagged = contact["decision"]["call"] == "unrecognised vessel"
        st.write(f"Unfamiliar score **{familiar['unfamiliar_score']}**, alarm level {familiar['alarm_level']}: "
                 + ("**it may be a kind the system never learned.**" if flagged else "nothing unusual."))
    with similar:
        st.markdown("#### Sounds most like")
        for tab, match in zip(st.tabs([spoken(m["kind"]) + " " * i for i, m in enumerate(contact["matches"])]), contact["matches"]):
            with tab:
                st.pyplot(picture(match["clip"], tall=False), width="stretch")
                st.audio(sound(match["clip"]), sample_rate=RATE)
                date = match["date"]
                st.caption(f"Recorded {date[6:]}/{date[4:6]}/{date[:4]}")

    st.markdown("#### Report")
    report = contact["report"]
    st.write(report["headline"])
    st.html("<ul>" + "".join(f'<li>{s["text"]} <span class="source">[{", ".join(s["evidence"])}]</span></li>' for s in report["statements"]) + "</ul>")
    st.caption("Written by my fine-tuned model on this computer, and checked by code." if contact["writer"] == "small model"
               else "Written from a template.")
