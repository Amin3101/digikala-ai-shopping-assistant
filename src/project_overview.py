"""Part 1 dataset overview dashboard, based on the submitted EDA notebook."""
from __future__ import annotations

import pandas as pd
import streamlit as st


def render_part1_overview() -> None:
    st.header("Part 1 — Dataset Overview & EDA")
    st.caption(
        "Dataset-level exploration based on data_overview.ipynb. "
        "These are descriptive statistics from the EDA run, not live database counts."
    )

    st.markdown("### Raw dataset coverage")
    cols = st.columns(4)
    cols[0].metric("Raw products", "1,283,496")
    cols[1].metric("Raw comments", "6,156,289")
    cols[2].metric("Product columns", "12")
    cols[3].metric("Comment columns", "15")

    st.markdown("### After exact-row deduplication")
    cols = st.columns(4)
    cols[0].metric("Product rows", "960,367")
    cols[1].metric("Unique products", "948,352")
    cols[2].metric("Comment rows", "6,154,971")
    cols[3].metric("Unique comment IDs", "6,153,060")

    cols = st.columns(2)
    cols[0].metric("Products with multiple rows", "11,785")
    cols[1].metric("Products with multiple sellers", "3,994")

    st.markdown("### Product category distribution")
    category_counts = pd.Series(
        {
            "Women's clothing": 77928,
            "Women's accessories": 57514,
            "Men's clothing": 55970,
            "Women's & men's accessories": 52644,
            "Toys": 42645,
            "Girls' clothing": 35260,
            "Women's gold jewelry": 32903,
            "Men's accessories": 32337,
            "Non-Persian printed books": 31792,
            "Stationery & paper": 30065,
        },
        name="Products",
    )
    st.bar_chart(category_counts.sort_values(), height=360)

    st.markdown("### Recommendation status distribution")
    status_counts = pd.Series(
        {
            "Recommended": 4_161_902,
            "No idea": 593_988,
            "Not recommended": 504_832,
            "Missing label": 894_249,
        },
        name="Comments",
    )
    status_pct = pd.Series(
        {
            "Recommended": 67.62,
            "No idea": 9.65,
            "Not recommended": 8.20,
            "Missing label": 14.53,
        },
        name="Percentage",
    )
    left, right = st.columns(2)
    with left:
        st.bar_chart(status_counts, height=260)
    with right:
        st.bar_chart(status_pct, height=260)
    st.caption(
        "Counts and percentages are copied from the EDA output after exact-row deduplication."
    )

    st.markdown("### Product price and rating profile")
    price_cols = st.columns(4)
    price_cols[0].metric("Mean minimum positive price", "9.14M")
    price_cols[1].metric("Median minimum positive price", "1.70M")
    price_cols[2].metric("90th percentile", "15.50M")
    price_cols[3].metric("99th percentile", "120.60M")
    st.caption(
        "Price values are in the dataset's original currency units. The large gap between "
        "median and upper percentiles indicates a strongly right-skewed price distribution."
    )

    rating_cols = st.columns(4)
    rating_cols[0].metric("Mean product rating", "30.41 / 100")
    rating_cols[1].metric("Median rating", "0 / 100")
    rating_cols[2].metric("75th percentile", "80 / 100")
    rating_cols[3].metric("Maximum rating", "100 / 100")

    st.markdown("### Review text and data quality")
    text_cols = st.columns(4)
    text_cols[0].metric("Mean review-body length", "48.2 chars")
    text_cols[1].metric("Median review-body length", "29 chars")
    text_cols[2].metric("90th percentile length", "106 chars")
    text_cols[3].metric("99th percentile length", "296 chars")

    quality = pd.Series(
        {
            "Repeated product IDs in raw data": 258_718,
            "Repeated comment IDs in raw data": 3_226,
            "Product IDs with conflicting fields": 11_785,
            "Comment IDs with conflicting core fields": 343,
        },
        name="IDs / groups",
    )
    st.bar_chart(quality, height=260)
    st.caption(
        "Repeated-ID counts are unique IDs that appeared more than once in the raw files; "
        "they are not counts of duplicate rows."
    )

    st.markdown("### Product–comment relationship")
    rel_cols = st.columns(3)
    rel_cols[0].metric("Unique products", "948,352")
    rel_cols[1].metric("Products with comments", "331,599")
    rel_cols[2].metric("Comment matching rate", "100.0%")
    st.success(
        "All comment product IDs in this EDA run matched a product record: "
        "6,154,971 matched comment rows and 0 unmatched rows."
    )

    st.markdown("### Key EDA observations")
    observations = [
        "The raw files contain 1.28M product rows and 6.16M comment rows.",
        "Product records contain substantially more repeated IDs than comment records; repeated product IDs can represent multiple offers/sellers or conflicting catalog fields.",
        "The recommendation label is missing for 14.53% of comment rows in the EDA snapshot.",
        "Recommended is the majority label (67.62%), so accuracy alone can hide weak performance on No Idea and Not Recommended.",
        "The product price distribution is strongly right-skewed; the median is much lower than the mean.",
        "Review body length is short for most records: median 29 characters.",
    ]
    for item in observations:
        st.markdown(f"- {item}")

    st.caption(
        "Source: uploaded data_overview(3).ipynb, FINAL EDA - PART 1 outputs. "
        "No raw CSV files are needed to display this historical EDA snapshot."
    )
