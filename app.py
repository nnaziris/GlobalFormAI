"""
GlobalFormAI Streamlit application.

This module loads curated drug and formulation data, provides several
search and analysis views, and connects selected compounds to the ChEMBL API.
"""

import re
import json
import math
import time

import streamlit as st
import pandas as pd
from pandas.api.types import is_categorical_dtype, is_numeric_dtype
import requests
from pathlib import Path

try:
    # RDKit is optional: the application can still start when it is unavailable.
    # A boolean flag controls whether similarity features are enabled.
    from rdkit import Chem, DataStructs  # type: ignore[import-not-found]
    from rdkit.Chem import MACCSkeys  # type: ignore[import-not-found]
    RDKIT_AVAILABLE = True
except ImportError:
    Chem = None
    DataStructs = None
    MACCSkeys = None
    RDKIT_AVAILABLE = False


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def _fetch_chembl_json(url, params=None):
    """Fetch and cache a successful JSON response from ChEMBL."""
    retryable_statuses = {500, 502, 503, 504}
    for attempt in range(2):
        response = requests.get(url, params=params, timeout=(5, 30))
        if response.status_code not in retryable_statuses or attempt == 1:
            break
        time.sleep(1)
    response.raise_for_status()
    return response.json()


def _fetch_chembl_molecules(chembl_ids):
    """Fetch ChEMBL molecule records in batches, indexed by ChEMBL ID."""
    url = "https://www.ebi.ac.uk/chembl/api/data/molecule.json"
    molecules_by_id = {}
    for start in range(0, len(chembl_ids), 100):
        batch = chembl_ids[start:start + 100]
        data = _fetch_chembl_json(url, {
            "molecule_chembl_id__in": ",".join(batch),
            "limit": len(batch),
            "format": "json",
        })
        molecules = data.get("molecules") if isinstance(data, dict) else None
        if not isinstance(molecules, list) or any(
            not isinstance(molecule, dict) for molecule in molecules
        ):
            raise ValueError("ChEMBL returned an unexpected candidate-property response.")
        molecules_by_id.update({
            molecule["molecule_chembl_id"]: molecule
            for molecule in molecules
            if molecule.get("molecule_chembl_id")
        })
    return molecules_by_id


FORMULATION_PROPERTY_FIELDS = {
    "Molecular Weight": ("full_mwt", "mw_freebase"),
    "ALogP": ("alogp",),
    "Polar Surface Area": ("psa",),
    "HBA": ("hba",),
    "HBD": ("hbd",),
    "#Rotatable Bonds": ("rtb",),
    "Aromatic Rings": ("aromatic_rings",),
}
FORMULATION_DESCRIPTOR_COLUMNS = list(FORMULATION_PROPERTY_FIELDS)


def extract_chembl_properties(compound_data):
    """Return molecular properties from a ChEMBL molecule record."""
    if not isinstance(compound_data, dict):
        return None
    return compound_data.get("molecule_properties") or None


def _get_chembl_formulation_descriptors(compound_data):
    """Extract the seven formulation descriptors provided by ChEMBL."""
    molecule_properties = extract_chembl_properties(compound_data)
    if molecule_properties is None:
        return None

    descriptors = {}
    for label, fields in FORMULATION_PROPERTY_FIELDS.items():
        for field in fields:
            try:
                value = float(molecule_properties[field])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(value):
                descriptors[label] = value
                break
    return descriptors if len(descriptors) == len(FORMULATION_DESCRIPTOR_COLUMNS) else None


def get_top_similar_products(
    selected_smiles,
    formulated_drugs_df,
    drug_products_df,
    formulations_df,
    excipients_df,
    top_n=10,
):
    """Rank formulations by MACCS/Tanimoto similarity."""
    if not selected_smiles or not RDKIT_AVAILABLE:
        return None
    selected_mol = Chem.MolFromSmiles(selected_smiles)
    if selected_mol is None:
        return None
    query_fp = MACCSkeys.GenMACCSKeys(selected_mol)

    products = formulated_drugs_df[
        ["product_id", "drug_substance", "pss_smiles"]
    ].dropna(subset=["pss_smiles"]).copy()
    products["smiles"] = products["pss_smiles"].astype(str).str.strip()
    products = products[products["smiles"].ne("")]
    if products.empty:
        return None
    products = products.merge(
        drug_products_df[["product_id", "product_name", "dosage_form"]].drop_duplicates(),
        on="product_id",
        how="left",
    )
    product_excipients = formulations_df[["product_id", "excipient_id"]].dropna(
        subset=["excipient_id"]
    ).merge(
        excipients_df[["excipient_id", "excipient_name"]],
        on="excipient_id",
        how="left",
    ).groupby("product_id")["excipient_name"].agg(
        lambda values: "; ".join(
            sorted({str(value) for value in values if pd.notna(value) and str(value).strip()})
        )
    ).rename("excipients")
    products = products.merge(product_excipients, on="product_id", how="left")

    results = []
    for row in products.itertuples(index=False):
        candidate_mol = Chem.MolFromSmiles(row.smiles)
        if candidate_mol is None:
            continue
        results.append({
            "product_id": row.product_id,
            "drug_substance": row.drug_substance,
            "product_name": row.product_name or "Unknown Product",
            "formulation_type": row.dosage_form or "N/A",
            "excipients": row.excipients or "N/A",
            "tanimoto_similarity": float(DataStructs.TanimotoSimilarity(
                query_fp, MACCSkeys.GenMACCSKeys(candidate_mol)
            )),
        })
    if not results:
        return None
    return (
        pd.DataFrame(results)
        .drop_duplicates(subset=["product_id", "product_name"])
        .sort_values("tanimoto_similarity", ascending=False)
        .head(top_n)
        .assign(tanimoto_similarity=lambda frame: frame["tanimoto_similarity"].round(4))
        .reset_index(drop=True)
    )


def get_top_euclidean_formulations(
    selected_compound_data,
    formulated_drugs_df,
    parent_drugs_df,
    drug_products_df,
    formulations_df,
    excipients_df,
    top_n=10,
):
    """Rank known formulations by scaled Euclidean distance and summarize excipients."""
    query_descriptors = _get_chembl_formulation_descriptors(selected_compound_data)
    if query_descriptors is None:
        return None, None

    candidates = formulated_drugs_df[
        ["product_id", "drug_substance", "parent_drug_id"]
    ].dropna(subset=["product_id", "parent_drug_id"]).merge(
        parent_drugs_df[["parent_drug_id", "p_chembl_id"]].drop_duplicates(
            subset=["parent_drug_id"]
        ),
        on="parent_drug_id",
        how="left",
    ).merge(
        drug_products_df[["product_id", "product_name", "dosage_form"]].drop_duplicates(
            subset=["product_id"]
        ),
        on="product_id",
        how="left",
    ).rename(columns={"dosage_form": "formulation_type"})
    candidates["p_chembl_id"] = candidates["p_chembl_id"].astype("string").str.strip()
    candidates = candidates.dropna(subset=["p_chembl_id"])
    candidates = candidates[candidates["p_chembl_id"].ne("")]
    if candidates.empty:
        return None, None

    molecules_by_id = _fetch_chembl_molecules(
        sorted(candidates["p_chembl_id"].unique())
    )
    descriptors_by_id = {
        chembl_id: _get_chembl_formulation_descriptors(molecule)
        for chembl_id, molecule in molecules_by_id.items()
    }
    candidates["descriptors"] = candidates["p_chembl_id"].map(descriptors_by_id)
    candidates = candidates.dropna(subset=["descriptors"]).reset_index(drop=True)
    if candidates.empty:
        return None, None

    formulation_excipients = formulations_df[["product_id", "excipient_id"]].dropna(
        subset=["product_id", "excipient_id"]
    ).merge(
        excipients_df[["excipient_id", "excipient_name"]],
        on="excipient_id",
        how="left",
    )
    excipients_by_product = formulation_excipients.dropna(
        subset=["excipient_name"]
    ).groupby("product_id")["excipient_name"].agg(
        lambda names: sorted(set(names.astype(str).str.strip()) - {""})
    ).to_dict()

    descriptor_matrix = pd.DataFrame(
        candidates["descriptors"].tolist(),
        dtype=float,
    )
    descriptor_scales = descriptor_matrix.std(axis=0, ddof=0).replace(0, 1)
    query_vector = pd.Series(query_descriptors, dtype=float)
    candidates["euclidean_distance"] = (
        (descriptor_matrix - query_vector) / descriptor_scales
    ).pow(2).sum(axis=1).pow(0.5)
    candidates["excipient_list"] = candidates["product_id"].map(
        excipients_by_product
    ).apply(lambda names: names if isinstance(names, list) else [])
    candidates["excipients"] = candidates["excipient_list"].apply(
        lambda names: "; ".join(names) or "N/A"
    )
    nearest_formulations = candidates.sort_values(
        ["euclidean_distance", "product_id"]
    ).drop_duplicates(
        subset=["product_id", "product_name"]
    ).head(top_n).reset_index(drop=True)
    recommended_excipients = nearest_formulations[
        ["product_id", "euclidean_distance", "excipient_list"]
    ].explode("excipient_list").dropna(subset=["excipient_list"]).groupby(
        "excipient_list", as_index=False
    ).agg(
        neighboring_formulations=("product_id", "nunique"),
        closest_formulation_distance=("euclidean_distance", "min"),
    ).rename(
        columns={"excipient_list": "excipient"}
    ).sort_values(
        ["neighboring_formulations", "closest_formulation_distance", "excipient"],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    return nearest_formulations, recommended_excipients


def main():
    # Load CSV tables once into session state so searches and filters persist
    # while the user moves between Streamlit reruns and app tabs.
    if "dataframes" not in st.session_state:
        st.session_state.dataframes = {
            "formulated_drugs": pd.read_csv("files/formulated_drugs.csv"),
            "drug_products": pd.read_csv("files/drug_products.csv"),
            "excipients": pd.read_csv("files/excipients.csv"),
            "formulations": pd.read_csv("files/formulations.csv"),
            "parent_drugs": pd.read_csv("files/parent_drugs.csv"),
        }
    # Load the precomputed excipient co-occurrence associations.
    if "excipient_associations" not in st.session_state.dataframes:
        st.session_state.dataframes["excipient_associations"] = pd.read_excel(
            "files/excipient_association.xlsx"
        )

    if "page" not in st.session_state:
        st.session_state.page = 1
    if "show_expanders" not in st.session_state:
        st.session_state.show_expanders = False
    if "active_tab" not in st.session_state:
        st.session_state.active_tab = "home"

    def reset_database_view():
        st.session_state.page = 1
        st.session_state.drug_substance_page = 1
        st.session_state.excipient_page = 1
        st.session_state.show_expanders = False
        st.session_state.pop("selected_product_id", None)
        st.session_state.pop("selected_product_name", None)

    def navigate_to_tab(tab):
        reset_database_view()
        st.session_state.database_search = ""
        st.session_state.active_tab = tab

    # Configure browser title, favicon, and the wide-page layout.
    st.set_page_config(page_title="GlobalFormAI", page_icon=Path("files/icon.png"), layout="wide")

    # Shared introduction shown only on the Home view.
    introduction = """
        ### Introduction:

        This database provides information on drug molecules and products for low-income countries, aiming to assist third-world scientists and manufacturers to develop new products
        and facilitate the employment of bio-enabling formaulations.
    
        Use the buttons above to explore three applications built using this data.
    """
    # App-wide CSS used to center the title and resize navigation controls.
    st.markdown(
        """
        <style>
        .center-title {
            text-align: center;
            font-size: 2.5em;
            font-weight: bold;
        }
        .st-key-main_navigation button {
            font-size: 16;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
    # Display a banner image when it exists; otherwise use a text title fallback.
    title_image_path = Path("files/title.png")
    if title_image_path.exists():
        _, title_column, _ = st.columns([1, 2, 1])
        with title_column:
            st.image(str(title_image_path), width="stretch")
    else:
        st.markdown('<div class="center-title">💊 GlobalFormAI 💊</div>', unsafe_allow_html=True)

    # Approved Product Database tab
    def explore_database():
        # Render database guidance before the interactive search interface.
        st.markdown("""
        Use the search bar below to investigate drug products, their drug substances, dosage forms, therapeutic areas and excipients.
        Searches across these elements will provide related information from approved global health products in the database.
        These products are curated from the European Medicines Agency central register, the WHO prequalification list and other repositories.
        Try typing in an active ingredient, product name, or excipient to see the relationships between them.
        
        Click "More Details" to learn more about a drug product.
        """)

        def display_tile_interface(active_tab):
            # Build a context-specific search field and normalize the user's text.
            placeholder = (
                "Search products, substances, dosage forms, therapeutic areas, or excipients"
                if active_tab == "drug_products"
                else None
            )
            search_term = st.text_input(
                "Database Search:"
                if active_tab == "drug_products"
                else f"{active_tab.replace('_', ' ').title()} search:",
                placeholder=placeholder,
                help=(
                    "Search product details, dosage forms, therapeutic areas, drug substances, or excipients."
                    if active_tab == "drug_products"
                    else None
                ),
                key="database_search",
                on_change=reset_database_view,
            )
            search_query = search_term.strip()
            search_pattern = rf"(?<!\w){re.escape(search_query)}(?!\w)"
            df = st.session_state.dataframes[active_tab]

            # Reset result pages when a new search term is entered.
            if st.session_state.get("last_product_search") != search_term:
                st.session_state.page = 1
                st.session_state.drug_substance_page = 1
                st.session_state.excipient_page = 1
                st.session_state.last_product_search = search_term

            def render_pagination_bar(label, page_key, total_pages):
                # Shared first/previous/next/last controls for paged result columns.
                current_page = st.session_state[page_key]
                with st.container(
                    horizontal=True,
                    vertical_alignment="center",
                    gap="xsmall",
                ):
                    if st.button(
                        "First",
                        key=f"{page_key}_first",
                        disabled=current_page <= 1,
                        help=f"Go to first {label} page",
                    ):
                        st.session_state[page_key] = 1
                        st.rerun()

                    if st.button(
                        "◀",
                        key=f"{page_key}_previous",
                        disabled=current_page <= 1,
                        help=f"Previous {label} page",
                    ):
                        st.session_state[page_key] -= 1
                        st.rerun()

                    if st.button(
                        "▶",
                        key=f"{page_key}_next",
                        disabled=current_page >= total_pages,
                        help=f"Next {label} page",
                    ):
                        st.session_state[page_key] += 1
                        st.rerun()

                    if st.button(
                        "Last",
                        key=f"{page_key}_last",
                        disabled=current_page >= total_pages,
                        help=f"Go to last {label} page",
                    ):
                        st.session_state[page_key] = total_pages
                        st.rerun()

            def render_search_coverage(label, count, total, color, graph_title=None):
                # Draw a circular percentage chart for the number of matches found.
                percentage = (count / total * 100) if total else 0
                remainder = 100 - percentage
                graph_title = graph_title or f"{label.title()} found in search-result products"
                st.markdown(
                    f"""
                    <div style="margin-top: 0.35rem; text-align: center;">
                        <div style="font-size: 0.82rem; margin-bottom: 0.35rem;">
                            {graph_title}
                        </div>
                        <svg width="112" height="112" viewBox="0 0 112 112" role="img"
                             aria-label="{percentage:.1f}% of {label} are found in search-result products">
                            <circle cx="56" cy="56" r="42" fill="none"
                                    stroke="#e8eaed" stroke-width="14"></circle>
                            <circle cx="56" cy="56" r="42" fill="none"
                                    stroke="{color}" stroke-width="14"
                                    stroke-linecap="round"
                                    stroke-dasharray="{percentage * 2.638938:.1f} {remainder * 2.638938:.1f}"
                                    transform="rotate(-90 56 56)"></circle>
                            <text x="56" y="52" text-anchor="middle"
                                  dominant-baseline="middle"
                                  style="font-size: 20px; font-weight: 700; fill: #262730;">
                                {percentage:.1f}%
                            </text>
                            <text x="56" y="72" text-anchor="middle"
                                  style="font-size: 11px; fill: #6b6f76;">
                                match
                            </text>
                        </svg>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(f"{count} of {total} {label}")

            if search_query:
                # Match the search against every value in the selected table.
                product_matches = df[
                    df.apply(
                        lambda row: row.astype("string").str.contains(
                            search_pattern, case=False, regex=True, na=False
                        ).any(),
                        axis=1,
                    )
                ]
                if active_tab == "drug_products":
                    # A product search can also find products through a substance or excipient.
                    related_product_ids = set(product_matches["product_id"].dropna())

                    formulated_drugs_df = st.session_state.dataframes["formulated_drugs"]
                    matching_substances = formulated_drugs_df[
                        formulated_drugs_df["drug_substance"].astype("string").str.contains(
                            search_pattern, case=False, regex=True, na=False
                        )
                    ]
                    has_matching_substances = not matching_substances.empty
                    related_product_ids.update(
                        matching_substances["product_id"].dropna()
                    )

                    formulations_df = st.session_state.dataframes["formulations"]
                    excipients_df = st.session_state.dataframes["excipients"]
                    matching_excipient_ids = excipients_df.loc[
                        excipients_df["excipient_name"].astype("string").str.contains(
                            search_pattern, case=False, regex=True, na=False
                        ),
                        "excipient_id",
                    ]
                    has_matching_excipients = not matching_excipient_ids.empty
                    matching_excipient_products = formulations_df[
                        formulations_df["excipient_id"].isin(matching_excipient_ids)
                    ]
                    related_product_ids.update(
                        matching_excipient_products["product_id"].dropna()
                    )
                    filtered_df = df[df["product_id"].isin(related_product_ids)]
                else:
                    filtered_df = product_matches
            else:
                filtered_df = df

            if active_tab == "drug_products":
                # The product database uses three linked columns:
                # drug substances, matching products, and excipients.
                database_columns = st.columns(3)

                with database_columns[0]:
                    # Prepare and paginate the unique drug substances.
                    formulated_drugs_df = st.session_state.dataframes["formulated_drugs"]
                    substance_products = formulated_drugs_df[
                        ["drug_substance", "product_id"]
                    ].dropna(subset=["drug_substance"]).copy()
                    substance_products["drug_substance"] = substance_products[
                        "drug_substance"
                    ].astype(str).str.strip()
                    substance_products = substance_products[
                        substance_products["drug_substance"].ne("")
                    ]
                    if search_query:
                        if has_matching_substances:
                            substance_products = substance_products[
                                substance_products["drug_substance"].str.contains(
                                    search_pattern, case=False, regex=True, na=False
                                )
                            ]
                        else:
                            substance_products = substance_products[
                                substance_products["product_id"].isin(
                                    filtered_df["product_id"]
                                )
                            ]
                    drug_substances = sorted(
                        substance_products["drug_substance"].drop_duplicates(),
                        key=str.casefold,
                    )
                    substances_per_page = 10
                    total_substance_pages = max(
                        1,
                        (len(drug_substances) + substances_per_page - 1)
                        // substances_per_page,
                    )
                    if "drug_substance_page" not in st.session_state:
                        st.session_state.drug_substance_page = 1
                    st.session_state.drug_substance_page = min(
                        st.session_state.drug_substance_page, total_substance_pages
                    )
                    substance_start = (
                        st.session_state.drug_substance_page - 1
                    ) * substances_per_page
                    page_substances = drug_substances[
                        substance_start:substance_start + substances_per_page
                    ]

                    st.markdown("### :material/science: Drug Substances")
                    for substance in page_substances:
                        with st.expander(substance, expanded=False):
                            product_ids = substance_products.loc[
                                substance_products["drug_substance"].eq(substance),
                                "product_id",
                            ].dropna().unique()
                            related_product_names = df.loc[
                                df["product_id"].isin(product_ids), "product_name"
                            ].dropna().drop_duplicates()
                            st.write("**Related Drug Products:**")
                            if related_product_names.empty:
                                st.caption("No related products found.")
                            else:
                                for product_name in related_product_names:
                                    st.write(product_name)

                    render_pagination_bar(
                        "drug substance",
                        "drug_substance_page",
                        total_substance_pages,
                    )
                    st.caption(
                        f"Total results: {len(drug_substances)} | Page "
                        f"{st.session_state.drug_substance_page} of "
                        f"{total_substance_pages}"
                    )
                    if search_query:
                        all_substances = formulated_drugs_df[
                            "drug_substance"
                        ].astype("string").str.strip()
                        all_substances = all_substances[
                            all_substances.notna() & all_substances.ne("")
                        ].drop_duplicates()
                        result_product_ids = filtered_df["product_id"].dropna()
                        substances_in_result_products = formulated_drugs_df[
                            formulated_drugs_df["product_id"].isin(result_product_ids)
                        ]["drug_substance"].astype("string").str.strip()
                        substances_in_result_products = substances_in_result_products[
                            substances_in_result_products.notna()
                            & substances_in_result_products.ne("")
                        ].drop_duplicates()
                        matching_substance_count = len(substances_in_result_products)
                        render_search_coverage(
                            "drug substances",
                            matching_substance_count,
                            len(all_substances),
                            "#4C78A8",
                        )

                with database_columns[1]:
                    # Prepare and paginate the drug-product search results.
                    results_per_page = 10
                    total_results = len(filtered_df)
                    total_pages = max(
                        1, (total_results + results_per_page - 1) // results_per_page
                    )
                    st.session_state.page = min(st.session_state.page, total_pages)
                    start_idx = (st.session_state.page - 1) * results_per_page
                    page_results = filtered_df.iloc[start_idx:start_idx + results_per_page]

                    st.markdown("### :material/medication: Drug Products")
                    for row in page_results.itertuples():
                        with st.expander(f"{row.product_name}", expanded=False):
                            st.write("**Product ID:**", row.product_id)
                            st.write("**Therapeutic Area:**", row.therapeutic_area)
                            st.write("**Authorization Status:**", row.authorisation_status)
                            st.write("**Dosage Form:**", row.dosage_form)
                            st.write("**Route of Administration:**", row.route)
                            if st.button("More Details", key=f"details_{row.product_id}"):
                                st.session_state.selected_product_id = row.product_id
                                st.session_state.selected_product_name = row.product_name
                                st.session_state.show_expanders = True

                    render_pagination_bar("drug product", "page", total_pages)
                    st.caption(
                        f"Total results: {total_results} | Page "
                        f"{st.session_state.page} of {total_pages}"
                    )
                    if search_query:
                        render_search_coverage(
                            "drug products",
                            total_results,
                            len(df),
                            "#54A24B",
                            "Drug Products matching the search",
                        )

                with database_columns[2]:
                    # Join formulation records to excipients, then paginate unique names.
                    formulations_df = st.session_state.dataframes["formulations"]
                    excipients_df = st.session_state.dataframes["excipients"]
                    excipient_products = formulations_df[
                        ["product_id", "excipient_id"]
                    ].dropna(subset=["product_id", "excipient_id"]).merge(
                        excipients_df[["excipient_id", "excipient_name"]],
                        on="excipient_id",
                        how="inner",
                    )
                    excipient_products["excipient_name"] = (
                        excipient_products["excipient_name"].astype("string").str.strip()
                    )
                    excipient_products = excipient_products[
                        excipient_products["excipient_name"].notna()
                        & excipient_products["excipient_name"].ne("")
                    ].merge(
                        df[["product_id", "product_name"]].dropna(
                            subset=["product_name"]
                        ).drop_duplicates(),
                        on="product_id",
                        how="inner",
                    )
                    if search_query:
                        if has_matching_excipients:
                            excipient_products = excipient_products[
                                excipient_products["excipient_id"].isin(
                                    matching_excipient_ids
                                )
                            ]
                        else:
                            excipient_products = excipient_products[
                                excipient_products["product_id"].isin(
                                    filtered_df["product_id"]
                                )
                            ]
                    unique_excipients = sorted(
                        excipient_products["excipient_name"].drop_duplicates(),
                        key=str.casefold,
                    )
                    excipient_associations = st.session_state.dataframes[
                        "excipient_associations"
                    ]
                    excipients_per_page = 10
                    total_excipient_pages = max(
                        1,
                        (len(unique_excipients) + excipients_per_page - 1)
                        // excipients_per_page,
                    )
                    if "excipient_page" not in st.session_state:
                        st.session_state.excipient_page = 1
                    st.session_state.excipient_page = min(
                        st.session_state.excipient_page, total_excipient_pages
                    )
                    excipient_start = (
                        st.session_state.excipient_page - 1
                    ) * excipients_per_page
                    page_excipients = unique_excipients[
                        excipient_start:excipient_start + excipients_per_page
                    ]

                    st.markdown("### :material/category: Excipients")
                    for excipient in page_excipients:
                        with st.expander(excipient, expanded=False):
                            excipient_id = excipient_products.loc[
                                excipient_products["excipient_name"].eq(excipient),
                                "excipient_id",
                            ].iloc[0]
                            network = excipient_associations.loc[
                                excipient_associations["excipient_id"].eq(excipient_id)
                            ].sort_values(
                                ["percentage", "co_product_count", "co_excipient_name"],
                                ascending=[False, False, True],
                            ).head(5)
                            related_product_names = (
                                excipient_products.loc[
                                    excipient_products["excipient_name"].eq(excipient),
                                    "product_name",
                                ]
                                .drop_duplicates()
                            )
                            st.write("**Related Drug Products:**")
                            for product_name in related_product_names:
                                st.write(product_name)

                            # Render the selected excipient's top-five Graphviz network.
                            if not network.empty:
                                product_count = int(
                                    network["excipient_product_count"].iloc[0]
                                )
                                st.write(
                                    f"**Co-occurrence network** "
                                    f"({product_count} products contain this excipient)"
                                )
                                st.caption(
                                    "Each link shows the percentage of products containing "
                                    "this excipient that also contain the connected excipient."
                                )
                                graphviz_lines = [
                                    "graph excipient_cooccurrence {",
                                    '  graph [layout=twopi, root="center", ranksep=2, overlap=false];',
                                    '  node [shape=ellipse, style=filled, fontname="sans-serif", fontcolor="#FFFFFF"];',
                                    '  edge [fontname="sans-serif", fontsize=10, color="#8A8F98"];',
                                    f"  center [label={json.dumps(excipient, ensure_ascii=False)}, fillcolor=\"#2457A7\"];",
                                ]
                                for neighbor in network.itertuples(index=False):
                                    node_id = f"excipient_{int(neighbor.co_excipient_id)}"
                                    label = json.dumps(
                                        str(neighbor.co_excipient_name),
                                        ensure_ascii=False,
                                    )
                                    percentage = f"{neighbor.percentage:.1f}%"
                                    graphviz_lines.extend(
                                        [
                                            f"  {node_id} [label={label}, fillcolor=\"#54A24B\"];",
                                            f"  center -- {node_id} [label=\"{percentage}\"];",
                                        ]
                                    )
                                graphviz_lines.append("}")
                                st.graphviz_chart("\n".join(graphviz_lines))
                            else:
                                st.info("No other excipients are listed with this excipient.")

                    render_pagination_bar(
                        "excipient",
                        "excipient_page",
                        total_excipient_pages,
                    )
                    st.caption(
                        f"Total results: {len(unique_excipients)} | Page "
                        f"{st.session_state.excipient_page} of "
                        f"{total_excipient_pages}"
                    )
                    if search_query:
                        all_excipients = excipients_df[
                            "excipient_name"
                        ].astype("string").str.strip()
                        all_excipients = all_excipients[
                            all_excipients.notna() & all_excipients.ne("")
                        ].drop_duplicates()
                        result_product_ids = filtered_df["product_id"].dropna()
                        excipient_ids_in_result_products = formulations_df[
                            formulations_df["product_id"].isin(result_product_ids)
                        ]["excipient_id"].dropna()
                        matching_excipient_count = len(excipients_df[
                            excipients_df["excipient_id"].isin(
                                excipient_ids_in_result_products
                            )
                        ]["excipient_name"].astype("string").str.strip().dropna().drop_duplicates())
                        render_search_coverage(
                            "excipients",
                            matching_excipient_count,
                            len(all_excipients),
                            "#F58518",
                        )
            else:
                # Other database views show a single paged list of matching records.
                results_per_page = 10
                total_results = len(filtered_df)
                total_pages = max(
                    1, (total_results + results_per_page - 1) // results_per_page
                )
                st.session_state.page = min(st.session_state.page, total_pages)
                start_idx = (st.session_state.page - 1) * results_per_page
                page_results = filtered_df.iloc[start_idx:start_idx + results_per_page]

                st.markdown(
                    f"### :material/category: "
                    f"Search for {active_tab.replace('_', ' ').title()}:"
                )
                for row in page_results.itertuples():
                    with st.expander(f"{row.product_name}", expanded=False):
                        st.write("**Product ID:**", row.product_id)
                        st.write("**Therapeutic Area:**", row.therapeutic_area)
                        st.write("**Authorization Status:**", row.authorisation_status)
                        st.write("**Dosage Form:**", row.dosage_form)
                        st.write("**Route of Administration:**", row.route)
                        
                render_pagination_bar(
                    active_tab.replace("_", " "),
                    "page",
                    total_pages,
                )
                st.caption(
                    f"Total results: {total_results} | Page "
                    f"{st.session_state.page} of {total_pages}"
                )

        # Display detail about product
        def display_product_details():
            # Show a selected product's core metadata in a compact attribute table.
            if "selected_product_id" in st.session_state:
                product_id = st.session_state.selected_product_id
                product_name = st.session_state.selected_product_name
                product_df = st.session_state.dataframes["drug_products"]
                product_details = product_df[product_df["product_id"] == product_id].iloc[0]
                product_info = {
                    "Product Name": product_details.get("product_name"),
                    "Product ID": product_details.get("product_id", product_details.get("product_id", "N/A")),
                    "Therapeutic Area": product_details.get("therapeutic_area"),
                    "ATC Code": product_details.get("atc_code"),
                    "Therapeutic Group": product_details.get("therapeutic_group"),
                    "Indication": product_details.get("indication"),

                    "Authorization Status": product_details.get("authorisation_status"),
                    "Authorisation Date": product_details.get("authorisation_date"),
                    "Authorising Authority": product_details.get("authorising_authority"),
                    "Authorisation Holder": product_details.get("authorisation_holder"),
                    
                    "Dosage Form": product_details.get("dosage_form"),
                    "Route of Administration": product_details.get("route"),
                    "Packaging": product_details.get("packaging"),
                    "Shelf-life (months)": product_details.get("shelf_life"),
                    "Storage Conditions": product_details.get("storage_conditions"),
                    }
                
                product_info_df = pd.DataFrame(list(product_info.items()), columns=["Attribute", "Value"])
                st.subheader(f"📈 Detailed Information for {product_name} (Product ID: {product_id}):")
                st.table(product_info_df)

        if st.session_state.active_tab in st.session_state.dataframes:
            display_tile_interface(st.session_state.active_tab)

        if "selected_product_id" in st.session_state:
            display_product_details()

        st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
        
        if st.session_state.get("show_expanders", False):
            # When "More Details" is pressed, merge formulation records and
            # display their drug-substance and excipient properties below the table.

            # Retrieve DataFrames
            formulated_drugs_df = st.session_state.dataframes["formulated_drugs"]
            excipients_df = st.session_state.dataframes["excipients"]
            formulations_df = st.session_state.dataframes["formulations"]
            parent_drugs_df = st.session_state.dataframes["parent_drugs"]

            # Filter
            drugs_complete_df = formulated_drugs_df.merge(parent_drugs_df, on="parent_drug_id", how="left")
            drug_entries = drugs_complete_df[drugs_complete_df["product_id"] == st.session_state.selected_product_id]

            # Merge 
            formulations_excipients_df = formulations_df.merge(excipients_df, on="excipient_id", how="left")
            excipient_entries = formulations_excipients_df[formulations_excipients_df["product_id"] == st.session_state.selected_product_id]
            col_expander1, col_expander2 = st.columns(2)

            # Begin expanders
            with col_expander1:
                st.subheader("Drug(s):")
                column_names = {
                    "parent_drug_id": "Parent Drug ID",
                    "drug_substance": "Drug Substance Form in Product",
                    "actives_by_dose": "Drug Substance by Dose",
                    "dose_value": "Dose",
                    "dose_unit": "Dose Unit",
                    "p_smiles": "Drug Substance SMILES",
                }
                for i, row in drug_entries.iterrows():
                    with st.expander(f"{row['drug_substance']}"):
                        for column, display_name in column_names.items():
                            value = row.get(column, None)
                            if pd.notna(value): 
                                st.write(f"**{display_name}:** {value}", unsafe_allow_html=True)

            with col_expander2:
                st.subheader("Excipient(s):")
                column_names_excipient = {
                    "excipient_id": "Excipient ID",
                    "excipient_name": "Excipient Name",
                    "excipient_role": "Main Functional Role"
                }

                for i, row in excipient_entries.iterrows():
                    with st.expander(f"{row['excipient_name']}"):
                        for column, display_name in column_names_excipient.items():
                            value = row.get(column, None)
                            if pd.notna(value):
                                st.write(f"**{display_name}:** {value}", unsafe_allow_html=True)

    # Fetch drug data from ChEMBL API
    def fetch_chembl_data(drug_name=None, smiles=None):
        """Search ChEMBL by drug name or SMILES and return candidate molecules."""
        try:
            if drug_name:
                # Use the current molecule search endpoint
                url = "https://www.ebi.ac.uk/chembl/api/data/molecule/search"
                params = {
                    "q": drug_name,
                    "limit": 10,
                    "format": "json"
                }
                data = _fetch_chembl_json(url, params)
                # search endpoint returns results under 'molecules'
                return data.get("molecules", []) or data.get("molecule", []) or []
            
            elif smiles:
                # Search by SMILES using the molecule endpoint
                url = "https://www.ebi.ac.uk/chembl/api/data/molecule"
                params = {
                    "smiles": smiles,
                    "limit": 10,
                    "format": "json"
                }
                data = _fetch_chembl_json(url, params)
                # Try to handle paged/different response shapes
                if isinstance(data, dict):
                    return data.get("molecules", []) or data.get("molecule", []) or data.get("results", []) or []
                if isinstance(data, list):
                    return data
                return []
        except requests.exceptions.Timeout:
            st.warning("ChEMBL did not respond in time. Its service may be slow; please try again shortly.")
            return None
        except requests.exceptions.RequestException as e:
            st.warning(f"Could not search ChEMBL right now: {str(e)}")
            return None

    def fetch_chembl_compound_details(chembl_id):
        """Fetch the full ChEMBL record for one selected molecule."""
        try:
            if not chembl_id:
                return None
            url = f"https://www.ebi.ac.uk/chembl/api/data/molecule/{chembl_id}.json"
            return _fetch_chembl_json(url)
        except requests.exceptions.Timeout:
            st.warning("ChEMBL did not respond in time. Its service may be slow; please try again shortly.")
            return None
        except requests.exceptions.RequestException as e:
            st.warning(f"Could not fetch compound details from ChEMBL right now: {str(e)}")
            return None

    def extract_compound_smiles(compound_data=None, fallback=None):
        """Select the first available SMILES representation for similarity work."""
        if not isinstance(compound_data, dict):
            return fallback

        structures = compound_data.get("molecule_structures") or {}
        candidates = [
            structures.get("canonical_smiles"),
            structures.get("smiles"),
            structures.get("standard_smiles"),
            compound_data.get("canonical_smiles"),
            compound_data.get("smiles"),
            compound_data.get("molecule_smiles"),
            fallback,
        ]

        for value in candidates:
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    def get_freebase_name_and_details(selected_name, selected_compound):
        """Resolve a salt form to its parent drug and fetch parent ChEMBL properties."""
        normalized_name = re.sub(r"\s+", " ", str(selected_name or "").strip())
        normalized_key = normalized_name.casefold()

        parent_name = None
        formulated_drugs_df = st.session_state.dataframes["formulated_drugs"]

        # Prefer the application's curated drug-substance relationship.
        for _, row in formulated_drugs_df.iterrows():
            drug_substance = str(row.get("drug_substance", "")).strip()
            actives_by_dose = str(row.get("actives_by_dose", "")).strip()
            if drug_substance.casefold() == normalized_key:
                candidates = [
                    candidate.strip()
                    for candidate in actives_by_dose.replace(";", ",").split(",")
                    if candidate.strip()
                ]
                if candidates:
                    parent_name = candidates[0]
                    break

        # Fall back to removing a common salt/solvate suffix from the name.
        if parent_name is None:
            salt_suffix = (
                r"\s+(?:sulfate|hydrochloride|hydrobromide|mesylate|maleate|"
                r"tartrate|succinate|citrate|acetate|phosphate|besylate|"
                r"tosylate|fumarate|napsilate|hydrogen sulfate|hemihydrate|"
                r"dihydrate|hydrate|ethanolate|sodium|potassium|calcium)\b.*$"
            )
            stripped_name = re.sub(salt_suffix, "", normalized_name, flags=re.I).strip()
            if stripped_name and stripped_name.casefold() != normalized_key:
                parent_name = stripped_name

        if parent_name is None:
            return None, None

        compounds = fetch_chembl_data(drug_name=parent_name)
        if not compounds:
            return parent_name, None

        preferred = [
            compound for compound in compounds
            if str(compound.get("pref_name", "")).strip().casefold()
            == parent_name.casefold()
        ]
        parent_compound = preferred[0] if preferred else compounds[0]
        parent_chembl_id = parent_compound.get("molecule_chembl_id")
        if not parent_chembl_id:
            return parent_name, None

        parent_details = fetch_chembl_compound_details(parent_chembl_id)
        return parent_name, parent_details

    # Formulation Recommendation tab
    def formulation_recommendation():
        # This section searches ChEMBL, displays molecular details, and optionally
        # compares the selected structure with formulated products in the database.
        st.markdown("""
            This tool helps you find recommended formulations based on your drug selection. 
            Input a drug name or SMILES to retrieve the drug structure and properties from ChEMBL.
            """)
        
        st.subheader("🔬 Drug Structure & Properties Analyzer")

        def display_compound_details(compound_details, selected_compound, chembl_id, pref_name, similarity_key_source):
            # Shared renderer for either search method: structure, properties,
            # ChEMBL Rule of 5 status, and stored similarity results.
            st.markdown("---")
            col1, col2 = st.columns([1, 1])

            with col1:
                # Render the ChEMBL molecular structure image.
                st.subheader("🧬 Molecular Structure")
                st.markdown(
                    """
                    <style>
                    img {
                        background-color: white;
                        padding: 10px;
                        border-radius: 10px;
                    }
                    </style>
                    """,
                    unsafe_allow_html=True,
                )
                st.image(
                    f"https://www.ebi.ac.uk/chembl/api/data/image/{chembl_id}.svg",
                    width=500,
                )
                st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

            with col2:
                st.subheader("📊 Molecular Weight of the Drug")
                drug_properties = extract_chembl_properties(compound_details) or {}
                drug_molecular_weight = drug_properties.get("full_mwt")
                if drug_molecular_weight is None:
                    drug_molecular_weight = drug_properties.get("mw_freebase")
                st.table(
                    pd.DataFrame(
                        [
                            (
                                "Molecular Weight of the drug",
                                drug_molecular_weight
                                if drug_molecular_weight is not None
                                else "N/A",
                                "Molecular weight of the selected drug form, including its salt or solvate where applicable.",
                            )
                        ],
                        columns=["Property", "Value", "Meaning"],
                    )
                )

                parent_name, parent_details = get_freebase_name_and_details(
                    pref_name,
                    selected_compound,
                )
                if parent_details:
                    parent_properties = extract_chembl_properties(parent_details) or {}
                elif parent_name is None:
                    parent_name = pref_name
                    parent_properties = drug_properties
                else:
                    parent_properties = {}
                recommendation_compound = parent_details or compound_details
                if _get_chembl_formulation_descriptors(recommendation_compound) is None:
                    recommendation_compound = compound_details
                has_valid_recommendation_properties = (
                    _get_chembl_formulation_descriptors(recommendation_compound) is not None
                )

                st.subheader(
                    f"Calculated Properties from Parent Drug: {parent_name or 'Unavailable'}"
                )
                descriptions = {
                    "Molecular Weight": "Molecular weight of the parent-drug molecule.",
                    "ALogP": (
                        "Calculated logarithm of the octanol/water partition "
                        "coefficient; an estimate of lipophilicity."
                    ),
                    "#Rotatable Bonds": "Number of rotatable bonds.",
                    "Polar Surface Area": "Polar surface area (PSA), in square angstroms.",
                    "HBA": "Number of hydrogen-bond acceptors.",
                    "HBD": "Number of hydrogen-bond donors.",
                    "#RO5 Violations": "Number of Lipinski Rule of 5 violations reported by ChEMBL.",
                    "Aromatic Rings": "Number of aromatic rings in the molecule.",
                    "Heavy Atoms": "Number of non-hydrogen atoms.",
                    "QED Weighted": (
                        "Weighted Quantitative Estimate of Drug-likeness (QED) "
                        "score; higher values indicate greater drug-likeness."
                    ),
                    "Np Likeness Score": "Score estimating similarity to known natural products.",
                }
                parent_property_fields = [
                    ("Molecular Weight", "full_mwt", "mw_freebase"),
                    ("ALogP", "alogp", None),
                    ("#Rotatable Bonds", "rtb", None),
                    ("Polar Surface Area", "psa", None),
                    ("HBA", "hba", None),
                    ("HBD", "hbd", None),
                    ("#RO5 Violations", "num_ro5_violations", None),
                    ("Aromatic Rings", "aromatic_rings", None),
                    ("Heavy Atoms", "heavy_atoms", None),
                    ("QED Weighted", "qed_weighted", None),
                    ("Np Likeness Score", "np_likeness_score", None),
                ]
                if parent_properties:
                    property_rows = []
                    for label, field, fallback_field in parent_property_fields:
                        value = parent_properties.get(field)
                        if value is None and fallback_field:
                            value = parent_properties.get(fallback_field)
                        property_rows.append(
                            (
                                label,
                                "N/A" if value is None else value,
                                descriptions[label],
                            )
                        )
                    st.table(
                        pd.DataFrame(
                            property_rows,
                            columns=["Property", "Value", "Meaning"],
                        )
                    )

                    ro5_violations = parent_properties.get("num_ro5_violations")
                    try:
                        ro5_violation_count = float(ro5_violations)
                    except (TypeError, ValueError):
                        ro5_violation_count = None

                    if ro5_violation_count is not None:
                        if ro5_violation_count <= 1:
                            st.success(
                                "✅ Passes ChEMBL's Rule of 5 "
                                f"({ro5_violations} violation(s))"
                            )
                        else:
                            st.warning(
                                "⚠️ Fails ChEMBL's Rule of 5 "
                                f"({ro5_violations} violation(s))"
                            )
                    else:
                        st.info("ChEMBL Rule of 5 status is unavailable for this molecule.")
                elif parent_name:
                    st.warning(
                        f"Could not retrieve calculated properties for parent drug {parent_name}."
                    )
                else:
                    st.warning("Could not identify the parent drug for calculated properties.")

            st.markdown("---")
            # Reuse a cached similarity result only for the exact molecule and SMILES
            # context, preventing stale results after a different search is made.
            st.subheader("🔍 Molecular Similarity")
            selected_smiles = extract_compound_smiles(
                compound_details,
                selected_compound.get("smiles"),
            )
            similarity_context = (chembl_id, selected_smiles)
            has_similarity_result = (
                st.session_state.get("similarity_context") == similarity_context
            )
            similar_products = (
                st.session_state.get("similarity_results")
                if has_similarity_result
                else None
            )
            st.caption(
                "Tanimoto similarity compares MACCS fingerprints; scores range from "
                "0 to 1, with higher scores indicating more shared structural features."
            )
            similarity_button_key = (
                f"run_similarity_{chembl_id}_{pref_name}_{abs(hash(similarity_key_source or 'default'))}"
            )
            if st.button("Run Similarity Test", key=similarity_button_key):
                st.session_state["similarity_context"] = similarity_context
                st.session_state["similarity_results"] = get_top_similar_products(
                    selected_smiles,
                    st.session_state.dataframes["formulated_drugs"],
                    st.session_state.dataframes["drug_products"],
                    st.session_state.dataframes["formulations"],
                    st.session_state.dataframes["excipients"],
                    top_n=10,
                )
                st.rerun()

            if similar_products is not None:
                st.dataframe(
                    similar_products[
                        [
                            "drug_substance",
                            "product_name",
                            "formulation_type",
                            "excipients",
                            "tanimoto_similarity",
                        ]
                    ].rename(
                        columns={
                            "drug_substance": "Drug Substance",
                            "product_name": "Product",
                            "formulation_type": "Formulation Type",
                            "excipients": "Excipients",
                            "tanimoto_similarity": "Similarity",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )
            elif has_similarity_result:
                st.warning("No comparable product structures were found for this molecule.")
            elif RDKIT_AVAILABLE:
                st.info("Click 'Run Similarity Test' to compare this molecule against the product database.")
            else:
                st.info("Install RDKit to enable Tanimoto similarity calculations.")

            st.markdown("---")
            st.subheader("🔍 Euclidean Distance")
            st.caption(
                "Euclidean distance uses only Molecular Weight, ALogP, Polar Surface "
                "Area, HBA, HBD, #Rotatable Bonds, and Aromatic Rings; each is scaled "
                "by its standard deviation across candidate formulations."
            )
            recommendation_context = (chembl_id, selected_smiles)
            recommendation_key = (
                "run_excipient_recommendation_"
                f"{chembl_id}_{abs(hash(similarity_key_source or 'default'))}"
            )
            if st.button(
                "Run Nearest Neighbor Test",
                key=recommendation_key,
                disabled=not has_valid_recommendation_properties,
            ):
                state = {"context": recommendation_context}
                try:
                    state["results"] = get_top_euclidean_formulations(
                        recommendation_compound,
                        st.session_state.dataframes["formulated_drugs"],
                        st.session_state.dataframes["parent_drugs"],
                        st.session_state.dataframes["drug_products"],
                        st.session_state.dataframes["formulations"],
                        st.session_state.dataframes["excipients"],
                    )
                except requests.exceptions.Timeout:
                    state["error"] = (
                        "ChEMBL did not respond in time loading candidate properties."
                    )
                except requests.exceptions.RequestException as error:
                    state["error"] = f"Could not load candidate properties: {error}"
                except ValueError as error:
                    state["error"] = str(error)
                st.session_state["excipient_recommendation"] = state

            state = st.session_state.get("excipient_recommendation", {})
            if state.get("context") == recommendation_context:
                if "error" in state:
                    st.error(state["error"])
                else:
                    nearest_formulations, recommended_excipients = state["results"]
                    if nearest_formulations is None:
                        st.warning("No formulations with all seven ChEMBL descriptors were found.")
                    else:
                        st.dataframe(
                            nearest_formulations[
                                [
                                    "drug_substance",
                                    "product_name",
                                    "formulation_type",
                                    "excipients",
                                    "euclidean_distance",
                                ]
                            ].rename(
                                columns={
                                    "drug_substance": "Drug Substance",
                                    "product_name": "Product",
                                    "formulation_type": "Formulation Type",
                                    "euclidean_distance": "Euclidean Distance",
                                    "excipients": "Excipients",
                                }
                            ),
                            width="stretch",
                            hide_index=True,
                        )
                        if recommended_excipients.empty:
                            st.info("No excipients were listed for the nearest formulations.")
                        else:
                            st.dataframe(
                                recommended_excipients.rename(
                                    columns={
                                        "excipient": "Excipient",
                                        "neighboring_formulations": "Neighboring Formulations",
                                        "closest_formulation_distance": "Closest Formulation Distance",
                                    }
                                ),
                                width="stretch",
                                hide_index=True,
                            )
            elif has_valid_recommendation_properties:
                st.info("Click the button to compare formulations using ChEMBL descriptors.")
            else:
                st.warning("ChEMBL must provide all seven descriptors for this molecule.")

            st.markdown("---")
            st.write(f"**Drug Name:** {pref_name}")
            st.write(f"**ChEMBL ID:** {chembl_id}")
        
        # Formulation Recommendation: search by drug name
        tab1, tab2 = st.tabs(["Search by Drug Name", "Search by SMILES"])
        
        with tab1:
            # Search mode: accept a name, select a result, then fetch full details.
            st.write("**Search for a drug by name in ChEMBL database**")
            drug_name = st.text_input("Enter Drug Name:", key="drug_name_input", placeholder="e.g., Abacavir, Ibuprofen")
            
            if drug_name:
                with st.spinner("Searching ChEMBL database..."):
                    compounds = fetch_chembl_data(drug_name=drug_name)
                
                if compounds:
                    st.success(f"Found {len(compounds)} compound(s)")
                    
                    # Create a selectbox for multiple results
                    selected_idx = st.selectbox(
                        "Select a compound:",
                        range(len(compounds)),
                        format_func=lambda i: f"{compounds[i].get('pref_name', 'Unknown')} (ChEMBL ID: {compounds[i].get('molecule_chembl_id', 'N/A')})"
                    )
                    
                    selected_compound = compounds[selected_idx]
                    chembl_id = selected_compound.get('molecule_chembl_id', 'N/A')
                    pref_name = selected_compound.get('pref_name', 'Unknown')
                  
                    with st.spinner("Fetching compound details..."):
                        compound_details = fetch_chembl_compound_details(chembl_id)
                    
                    if compound_details:
                        display_compound_details(
                            compound_details,
                            selected_compound,
                            chembl_id,
                            pref_name,
                            drug_name,
                        )
                elif compounds is not None:
                    st.warning("No compounds found. Try a different search term.")
        
        # Formulation Recommendation: search by SMILES
        with tab2:
            # Search mode: accept a direct structure string and follow the same
            # compound-selection and detail-rendering workflow.
            st.write("**Enter a SMILES string directly to search ChEMBL**")
            smiles_input = st.text_area("Enter SMILES:", key="smiles_input", placeholder="e.g., CC(=O)Oc1ccccc1C(=O)O", height=80)
            
            if smiles_input:
                smiles_input = smiles_input.strip()
                
                with st.spinner("Searching ChEMBL for SMILES..."):
                    compounds = fetch_chembl_data(smiles=smiles_input)
                
                if compounds:
                    st.success(f"Found {len(compounds)} compound(s)")
                    
                    # Create a selectbox for multiple results
                    selected_idx = st.selectbox(
                        "Select a compound:",
                        range(len(compounds)),
                        format_func=lambda i: f"{compounds[i].get('pref_name', 'Unknown')} (ChEMBL ID: {compounds[i].get('molecule_chembl_id', 'N/A')})",
                        key="smiles_selectbox"
                    )
                    
                    selected_compound = compounds[selected_idx]
                    chembl_id = selected_compound.get('molecule_chembl_id', 'N/A')
                    pref_name = selected_compound.get('pref_name', 'Unknown')
                    
                    with st.spinner("Fetching compound details..."):
                        compound_details = fetch_chembl_compound_details(chembl_id)
                    
                    if compound_details:
                        display_compound_details(
                            compound_details,
                            selected_compound,
                            chembl_id,
                            pref_name,
                            smiles_input,
                        )
                elif compounds is not None:
                    st.warning("No compounds found for this SMILES string. Try a different structure.")

    # Formulation Design tab
    def formulation_design():
        # Placeholder: no UI implementation is present yet. The function currently
        # returns without changing the page so navigation can be developed later.
        return

    # Main app tab navigation
    # Each button resets database state before the routing block renders the page.
    with st.container(horizontal=True, key="main_navigation"):
        st.button(
            "Home",
            icon=":material/home:",
            help="Home",
            key="home_navigation",
            width=100,
            on_click=navigate_to_tab,
            args=("home",),
        )
        st.button(
            "Approved Product Database",
            width="stretch",
            on_click=navigate_to_tab,
            args=("drug_products",),
        )
        st.button(
            "Formulation Recommendation",
            width="stretch",
            on_click=navigate_to_tab,
            args=("formulation_recommendation",),
        )
        st.button(
            "Formulation Design",
            width="stretch",
            on_click=navigate_to_tab,
            # Preserve the existing route value while resetting database state.
            args=("association_rules",),
        )

    # Home tab content
    if st.session_state.get("active_tab") == "home":
        st.markdown(introduction)
    # Approved Product Database tab content
    elif st.session_state.get("active_tab") == "drug_products":
        explore_database()
    # Formulation Recommendation tab content
    elif st.session_state.get("active_tab") == "formulation_recommendation":
        formulation_recommendation()
    # Formulation Design tab content
    elif st.session_state.get("active_tab") == "formulation_design":
        formulation_design()

    # Global disclaimer shown at the bottom of every tab.
    st.markdown("""
        Please note that the data shown in on this page may not be up to date, and should therefore not
        be used for clinical decision-making.
        """)

if __name__ == "__main__":
    main()

# App-wide background style. This runs after main() during direct script execution.
st.markdown("""
<style>
body {
    background-color: white;
}
.stApp {
    background-color: white;
}
</style>
""", unsafe_allow_html=True)
