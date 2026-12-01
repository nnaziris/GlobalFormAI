import streamlit as st
import pandas as pd
import networkx as nx
from pyvis.network import Network
from pandas.api.types import is_categorical_dtype, is_numeric_dtype
import requests
from pathlib import Path

try:
    # RDKit is optional for this app; if it is not installed, the app should
    # continue running and show the fallback UI instead of crashing.
    from rdkit import Chem, DataStructs  # type: ignore[import-not-found]
    from rdkit.Chem import MACCSkeys  # type: ignore[import-not-found]
    RDKIT_AVAILABLE = True
except ImportError:
    Chem = None
    DataStructs = None
    MACCSkeys = None
    RDKIT_AVAILABLE = False

def main():
    if "dataframes" not in st.session_state:
        st.session_state.dataframes = {
            "formulated_drugs": pd.read_csv("files/formulated_drugs.csv"),
            "drug_products": pd.read_csv("files/drug_products.csv"),
            "excipients": pd.read_csv("files/excipients.csv"),
            "formulations": pd.read_csv("files/formulations.csv"),
            "parent_drugs": pd.read_csv("files/parent_drugs.csv"),
            "association_rules": pd.read_csv("files/streamlit_app_data.csv") 
        }

    if "page" not in st.session_state:
        st.session_state.page = 1
    if "show_expanders" not in st.session_state:
        st.session_state.show_expanders = False
    if "active_tab" not in st.session_state:
        st.session_state.active_tab = "home"

    st.set_page_config(page_title="GlobalFormAI", page_icon=Path("files/icon.png"), layout="wide")

    introduction = """
        ### Introduction:

        This database provides information on drug molecules and products for low-income countries, aiming to assist third-world scientists and manufacturers to develop new products
        and facilitate the employment of bio-enabling formaulations.
    
        Use the buttons above to explore three applications built using this data.
    """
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
    title_image_path = Path("files/title.png")
    if title_image_path.exists():
        _, title_column, _ = st.columns([1, 2, 1])
        with title_column:
            st.image(str(title_image_path), width="stretch")
    else:
        st.markdown('<div class="center-title">💊 GlobalFormAI 💊</div>', unsafe_allow_html=True)

    # Approved Product Database tab
    def explore_database():
        st.markdown("""
        Use the search bar below to see if a particular drug product is captured by our database! Searches are filtered by the product"s
        proprietary name as it appears in the European Medicines Agency central register. Click "More Details" to learn more about the product.

        Please note that this interface is intended for illustrative purposes only, and not all data fields are accessible via this interface.
        """)
        def display_tile_interface(active_tab):
            placeholder = "e.g., Abacavir, Ibuprofen" if active_tab == "drug_products" else None
            search_term = st.text_input(
                f"{active_tab.replace('_', ' ').title()} search:",
                placeholder=placeholder,
                help="Search product details or drug substances in formulated drugs." if active_tab == "drug_products" else None,
            )
            df = st.session_state.dataframes[active_tab]

            if active_tab == "drug_products":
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
                drug_substances = sorted(
                    substance_products["drug_substance"].drop_duplicates(),
                    key=str.casefold,
                )
                substances_per_page = 12
                total_substance_pages = max(
                    1, (len(drug_substances) + substances_per_page - 1) // substances_per_page
                )
                if "drug_substance_page" not in st.session_state:
                    st.session_state.drug_substance_page = 1
                st.session_state.drug_substance_page = min(
                    st.session_state.drug_substance_page, total_substance_pages
                )
                substance_start = (st.session_state.drug_substance_page - 1) * substances_per_page
                page_substances = drug_substances[
                    substance_start:substance_start + substances_per_page
                ]

                st.subheader("Drug Substances")
                num_cols = 4
                for i in range(0, len(page_substances), num_cols):
                    cols = st.columns(num_cols)
                    for j, substance in enumerate(page_substances[i:i + num_cols]):
                        product_ids = substance_products.loc[
                            substance_products["drug_substance"].eq(substance), "product_id"
                        ].dropna().unique()
                        related_product_names = df.loc[
                            df["product_id"].isin(product_ids), "product_name"
                        ].dropna().drop_duplicates()
                        with cols[j]:
                            with st.expander(substance, expanded=False):
                                st.write("**Related Drug Products:**")
                                if related_product_names.empty:
                                    st.caption("No related products found.")
                                else:
                                    for product_name in related_product_names:
                                        st.write(product_name)

                substance_controls = st.columns([1, 1])
                with substance_controls[0]:
                    prev_next_substance_cols = st.columns([1, 1])
                    with prev_next_substance_cols[0]:
                        if st.button("◀", key="prev_substance_page") and st.session_state.drug_substance_page > 1:
                            st.session_state.drug_substance_page -= 1
                    with prev_next_substance_cols[1]:
                        if st.button("▶", key="next_substance_page") and st.session_state.drug_substance_page < total_substance_pages:
                            st.session_state.drug_substance_page += 1
                st.caption(
                    f"Page {st.session_state.drug_substance_page} of {total_substance_pages} drug substance pages"
                )
            
            # Reset the page number to 1 
            if search_term:
                st.session_state.page = 1
            
            # Filter DataFrame 
            if search_term:
                product_matches = df[
                    df.apply(
                        lambda row: row.astype(str).str.contains(
                            search_term, case=False, regex=False
                        ).any(),
                        axis=1,
                    )
                ]
                if active_tab == "drug_products":
                    formulated_drugs_df = st.session_state.dataframes["formulated_drugs"]
                    matching_substances = formulated_drugs_df[
                        formulated_drugs_df["drug_substance"].astype(str).str.contains(
                            search_term, case=False, regex=False, na=False
                        )
                    ]
                    related_product_ids = matching_substances["product_id"].dropna().unique()
                    related_products = df[df["product_id"].isin(related_product_ids)]
                    filtered_df = pd.concat([product_matches, related_products]).drop_duplicates(
                        subset=["product_id"]
                    )
                else:
                    filtered_df = product_matches
            else:
                filtered_df = df

            results_per_page = 12
            total_results = len(filtered_df)
            total_pages = (total_results // results_per_page) + (1 if total_results % results_per_page > 0 else 0)
            start_idx = (st.session_state.page - 1) * results_per_page
            end_idx = start_idx + results_per_page
            page_results = filtered_df.iloc[start_idx:end_idx]
            
            # Make result tiles
            st.subheader(f"🔍 Search Results for {active_tab.replace('_', ' ').title()}:")
            num_cols = 4 
            for i in range(0, len(page_results), num_cols):
                cols = st.columns(num_cols)
                for j, row in enumerate(page_results.iloc[i:i + num_cols].itertuples()):
                    with cols[j]:
                        with st.expander(f"{row.product_name}", expanded=False):
                            st.write("**Product ID:**", row.product_id)
                            st.write("**ATC Code:**", row.atc_code)
                            st.write("**Authorization Status:**", row.authorisation_status)
                            st.write("**Dosage Form:**", row.dosage_form)
                            st.write("**Therapeutic Group:**", row.therapeutic_group)
                            if st.button("More Details", key=f"details_{row.product_id}"):
                                st.session_state.selected_product_id = row.product_id
                                st.session_state.selected_product_name = row.product_name
                                st.session_state.show_expanders = True

            col_arrow = st.columns([1, 1]) 
            with col_arrow[0]:
                prev_next_cols = st.columns([1, 1]) 
                with prev_next_cols[0]:
                    if st.button("◀", key="prev_page") and st.session_state.page > 1:
                        st.session_state.page -= 1
                with prev_next_cols[1]:
                    if st.button("▶", key="next_page") and st.session_state.page < total_pages:
                        st.session_state.page += 1
            st.write(f"Total results found: {total_results} | Page {st.session_state.page} of {total_pages}")

        # Display detail about product
        def display_product_details():
            if "selected_product_id" in st.session_state:
                product_id = st.session_state.selected_product_id
                product_name = st.session_state.selected_product_name
                product_df = st.session_state.dataframes["drug_products"]
                product_details = product_df[product_df["product_id"] == product_id].iloc[0]
                product_info = {
                    "Product Name": product_details.get("product_name"),
                    "WHO Product ID": product_details.get("who_product_id", product_details.get("product_id", "N/A")),
                    "Authorization Status": product_details.get("authorisation_status"),
                    "Therapeutic Group": product_details.get("therapeutic_group"),
                    "Dosage Form": product_details.get("dosage_form"),
                    "Route of Administration": product_details.get("route"),
                    "Indication": product_details.get("indication"),
                    "Authorisation Date": product_details.get("authorisation_date"),
                    "Authorisation Holder": product_details.get("authorisation_holder")
                }
                
                product_info_df = pd.DataFrame(list(product_info.items()), columns=["Attribute", "Value"])
                st.subheader(f"📈 Detailed Information for {product_name} (Product ID: {product_id}):")
                st.table(product_info_df)
                display_boolean_row(product_details)

        def display_boolean_row(product_details):
            cols = st.columns(7) 
            boolean_fields = {
                "Additional Information": product_details.get("additional", False),
                "Generic": product_details.get("generic", False),
                "Orphan Drug": product_details.get("orphan", False),
                "Exceptional Authorization": product_details.get("exceptional", False),
                "Accelerated Approval": product_details.get("accelerated", False),
                "Conditional Approval": product_details.get("conditional", False),
                "Patient Safety": product_details.get("patient_safety", False)
            }

            for idx, (label, value) in enumerate(boolean_fields.items()):
                with cols[idx]:
                    display_boolean_box(value, label)

        # True false boxes
        def display_boolean_box(value, label):
            color = "#28a745" if value else "#dc3545"  
            text = "<b>True</b>" if value else "<b>False</b>" 
            box_style = "display: inline-block; padding: 8px 16px; background-color: {}; color: white; border-radius: 5px; font-size: 14px; text-align: center; width: 120px; margin: 4px;".format(color)
            st.markdown(f"<div style='{box_style}'>{label}: <br>{text}</div>", unsafe_allow_html=True)

        if st.session_state.active_tab in st.session_state.dataframes:
            display_tile_interface(st.session_state.active_tab)

        if "selected_product_id" in st.session_state:
            display_product_details()

        st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
        
        if st.session_state.get("show_expanders", False):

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
                    "drug_substance": "Drug Substance in Product",
                    "actives_by_dose": "Form of drug that dose refers to",
                    "fa": "Bioavailability (fa)",
                    "f": "Fraction Absorbed (f)",
                    "tmax": "Time to Maximum Plasma Concentration in hours (tmax)",
                    "vdss": "Volume of Distribution at steady state (L/kg)",
                    "clearance": "Clearance (mL/min)",
                    "fraction_unbound": "Fraction Unbound",
                    "mrt": "Mean Residence Time (hours)",
                    "terminal_half_life": "Terminal Half-Life (hours)",
                    "dose_value": "Dose",
                    "dose_unit": "Dose Unit",
                    "pss_inchi": "Formulated drug InChI",
                    "pss_inchikey": "Formulated drug InChI Key",
                    "pss_smiles": "Formulated drug SMILES",
                    "p_inchi": "Parent InChI",
                    "p_inchikey": "Parent InChI Key",
                    "p_smiles": "Parent SMILES",
                    "p_chembl_id": "Parent ChEMBL ID",
                    "notes": "Curation nodes"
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
                    "product_id": "Product ID",
                    "excipient_id": "Excipient ID",
                    "excipient_name": "Excipient Name",
                    "excipient_inchi": "Excipient InChI",
                    "excipient_inchikey": "Excipient InChI Key",
                    "excipient_chembl_id": "Excipient ChEMBL ID",
                    "excipient_pchem_cid": "Excipient PubChem CID"
                }

                for i, row in excipient_entries.iterrows():
                    with st.expander(f"{row['excipient_name']}"):
                        for column, display_name in column_names_excipient.items():
                            value = row.get(column, None)
                            if pd.notna(value): 
                                st.write(f"**{display_name}:** {value}", unsafe_allow_html=True)

    # Fetch drug data from ChEMBL API
    def fetch_chembl_data(drug_name=None, smiles=None):
        """Fetch drug data from ChEMBL API."""
        try:
            timeout = (5, 30)
            if drug_name:
                # Use the current molecule search endpoint
                url = "https://www.ebi.ac.uk/chembl/api/data/molecule/search"
                params = {
                    "q": drug_name,
                    "limit": 10,
                    "format": "json"
                }
                response = requests.get(url, params=params, timeout=timeout)
                response.raise_for_status()
                data = response.json()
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
                response = requests.get(url, params=params, timeout=timeout)
                response.raise_for_status()
                data = response.json()
                # Try to handle paged/different response shapes
                if isinstance(data, dict):
                    return data.get("molecules", []) or data.get("molecule", []) or data.get("results", []) or []
                if isinstance(data, list):
                    return data
                return []
        except requests.exceptions.RequestException as e:
            st.warning(f"ChEMBL is temporarily unavailable or slow to respond: {str(e)}")
            return []

    def fetch_chembl_compound_details(chembl_id):
        """Fetch detailed compound information from ChEMBL (molecule resource)."""
        try:
            if not chembl_id:
                return None
            url = f"https://www.ebi.ac.uk/chembl/api/data/molecule/{chembl_id}.json"
            response = requests.get(url, timeout=(5, 30))
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            st.warning(f"Could not fetch compound details from ChEMBL right now: {str(e)}")
            return None

    def extract_compound_smiles(compound_data=None, fallback=None):
        """Extract a usable SMILES string from ChEMBL compound details."""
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

    # Tanimoto similarity function using MACCS keys
    def get_top_similar_products(selected_smiles, top_n=10):
        """Return the most similar products by Tanimoto similarity using MACCS keys."""
        if not selected_smiles or not RDKIT_AVAILABLE:
            return None

        selected_mol = Chem.MolFromSmiles(selected_smiles)
        if selected_mol is None:
            return None

        query_fp = MACCSkeys.GenMACCSKeys(selected_mol)

        product_df = st.session_state.dataframes["formulated_drugs"].copy()
        product_df = product_df[["product_id", "drug_substance", "pss_smiles"]].dropna(subset=["pss_smiles"]).copy()
        product_df = product_df[product_df["pss_smiles"].astype(str).str.strip() != ""].copy()

        if product_df.empty:
            return None

        product_df["smiles"] = product_df["pss_smiles"].astype(str).str.strip()
        product_df = product_df.merge(
            st.session_state.dataframes["drug_products"][["product_id", "product_name", "dosage_form"]].drop_duplicates(),
            on="product_id",
            how="left",
        )

        excipient_df = st.session_state.dataframes["formulations"].copy()
        excipient_df = excipient_df[["product_id", "excipient_id"]].dropna(subset=["excipient_id"]).copy()
        excipient_df = excipient_df.merge(
            st.session_state.dataframes["excipients"][["excipient_id", "excipient_name"]],
            on="excipient_id",
            how="left",
        )
        excipient_df = excipient_df.groupby("product_id")["excipient_name"].agg(
            lambda values: "; ".join(sorted({str(v) for v in values if pd.notna(v) and str(v).strip()}))
        ).reset_index().rename(columns={"excipient_name": "excipients"})

        product_df = product_df.merge(excipient_df, on="product_id", how="left")

        results = []
        for _, row in product_df.iterrows():
            candidate_smiles = row.get("smiles")
            if not candidate_smiles:
                continue
            candidate_mol = Chem.MolFromSmiles(candidate_smiles)
            if candidate_mol is None:
                continue
            candidate_fp = MACCSkeys.GenMACCSKeys(candidate_mol)
            score = DataStructs.TanimotoSimilarity(query_fp, candidate_fp)
            results.append({
                "product_id": row.get("product_id"),
                "drug_substance": row.get("drug_substance", "N/A"),
                "product_name": row.get("product_name", "Unknown Product"),
                "formulation_type": row.get("dosage_form", "N/A"),
                "excipients": row.get("excipients", "N/A"),
                "tanimoto_similarity": float(score),
            })

        if not results:
            return None

        similarity_df = pd.DataFrame(results)
        similarity_df = similarity_df.drop_duplicates(subset=["product_id", "product_name"]).sort_values(
            "tanimoto_similarity",
            ascending=False,
        ).head(top_n)
        similarity_df["tanimoto_similarity"] = similarity_df["tanimoto_similarity"].round(4)
        return similarity_df.reset_index(drop=True)

    # Extract molecular properties from ChEMBL compound data
    def extract_chembl_properties(compound_data):
        """Extract molecular properties from ChEMBL compound data"""
        if not compound_data:
            return None
        
        properties = {
            "Molecular Weight": "N/A",
            "LogP (Crippen)": "N/A",
        }
        properties["HB Donors"] = "N/A"
        properties["HB Acceptors"] = "N/A"
        
        # Extract available properties from ChEMBL data
        def safe_float(value):
                try:
                    return round(float(value), 2)
                except (TypeError, ValueError):
                    return "N/A"

        if "molecule_properties" in compound_data:
            props = compound_data["molecule_properties"]
           
            properties["Molecular Weight"] = safe_float(
                props.get("mw_freebase")
            )

            properties["LogP (Crippen)"] = safe_float(
                props.get("alogps")
            )

            properties["CX LogP"] = safe_float(
                props.get("cx_logp")
            )

            properties["CX LogD7.4"] = safe_float(
                props.get("cx_logd")
            )

            if props.get("num_h_donors") is not None:
                properties["HB Donors"] = props["num_h_donors"]

            if props.get("num_h_acceptors") is not None:
                properties["HB Acceptors"] = props["num_h_acceptors"]

            properties["TPSA"] = safe_float(
                props.get("tpsa")
            )

        if "molecule_chembl_id" in compound_data:
            properties["image_url"] = (
                f"https://www.ebi.ac.uk/chembl/api/data/image/"
                f"{compound_data['molecule_chembl_id']}.svg"
            )
              
        # Add image URL if available
        if "image_file" in compound_data:
            properties["image_url"] = f"https://www.ebi.ac.uk/chembl/api/data/image/{compound_data['molecule_chembl_id']}.svg"
        
        return properties if properties else None

    def get_lipinski_compliance(descriptors):
        """Check Lipinski's Rule of 5 compliance"""
        if not descriptors:
            return None
        
        violations = 0
        issues = []
        
        # Extract numeric values for comparison
        mw = descriptors.get("Molecular Weight")
        logp = descriptors.get("LogP (Crippen)")
        hbd = descriptors.get("HB Donors")
        hba = descriptors.get("HB Acceptors")
        
        try:
            if mw and float(mw) > 500:
                violations += 1
                issues.append("MW > 500")
        except (ValueError, TypeError):
            pass
        
        try:
            if logp and logp != "N/A" and float(logp) > 5:
                violations += 1
                issues.append("LogP > 5")
        except (ValueError, TypeError):
            pass
        
        try:
            if hbd and int(hbd) > 5:
                violations += 1
                issues.append("HBD > 5")
        except (ValueError, TypeError):
            pass
        
        try:
            if hba and int(hba) > 10:
                violations += 1
                issues.append("HBA > 10")
        except (ValueError, TypeError):
            pass
        
        return {
            "violations": violations,
            "passes": violations <= 1,
            "issues": issues if issues else ["Passes all rules"]
        }

    # Formulation Recommendation tab
    def formulation_recommendation():
        st.markdown("""
            This tool helps you find recommended formulations based on your drug selection. 
            Input a drug name or SMILES to retrieve the drug structure and properties from ChEMBL.
            """)
        
        st.subheader("🔬 Drug Structure & Properties Analyzer")
        
        # Formulation Recommendation: search by drug name
        tab1, tab2 = st.tabs(["Search by Drug Name", "Search by SMILES"])
        
        with tab1:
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
                        st.markdown("---")
                        col1, col2 = st.columns([1, 1])
                        
                        with col1:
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
                                width=500
                            )
                            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
                       
                        with col2:
                            st.subheader("📊 Molecular Properties")
                            properties = extract_chembl_properties(compound_details)
                            
                            if properties:
                                # Remove image_url from display
                                display_props = {k: v for k, v in properties.items() if k != "image_url"}
                                prop_df = pd.DataFrame(list(display_props.items()), columns=["Property", "Value"])
                                st.table(prop_df)
                                
                                # Check Lipinski compliance
                                lipinski_check = get_lipinski_compliance(properties)
                                if lipinski_check:
                                    st.markdown("---")
                                    if lipinski_check["passes"]:
                                        st.success(f"✅ Passes Lipinski's Rule of 5 ({lipinski_check['violations']} violation(s))")
                                    else:
                                        st.warning(f"⚠️ Violates Lipinski's Rule of 5 ({lipinski_check['violations']} violation(s))")
                                    
                                    st.write(f"**Issues:** {', '.join(lipinski_check['issues'])}")
                            else:
                                st.warning("No properties available for this compound")

                        st.markdown("---")
                        st.subheader("🔍 Molecular Similarity")
                        selected_smiles = extract_compound_smiles(compound_details, selected_compound.get("smiles"))
                        similarity_context = (chembl_id, selected_smiles)
                        has_similarity_result = st.session_state.get("similarity_context") == similarity_context
                        similar_products = st.session_state.get("similarity_results") if has_similarity_result else None
                        if similar_products is not None:
                            st.dataframe(
                                similar_products[["drug_substance", "product_name", "formulation_type", "excipients", "tanimoto_similarity"]].rename(
                                    columns={
                                        "drug_substance": "Drug Substance",
                                        "product_name": "Product",
                                        "formulation_type": "Formulation Type",
                                        "excipients": "Excipients",
                                        "tanimoto_similarity": "Similarity",
                                    }
                                ),
                                use_container_width=True,
                                hide_index=True,
                            )
                        elif has_similarity_result:
                            st.warning("No comparable product structures were found for this molecule.")
                        else:
                            if RDKIT_AVAILABLE:
                                st.info("Click 'Run Similarity Test' to compare this molecule against the product database.")
                            else:
                                st.info("Install RDKit to enable Tanimoto similarity calculations.")

                        similarity_button_key = f"run_similarity_{chembl_id}_{pref_name}_{abs(hash(drug_name or 'default'))}"
                        if st.button("Run Similarity Test", key=similarity_button_key):
                            st.session_state["similarity_context"] = similarity_context
                            st.session_state["similarity_results"] = get_top_similar_products(selected_smiles, top_n=10)
                            st.rerun()

                        st.markdown("---")
                        st.write(f"**Drug Name:** {pref_name}")
                        st.write(f"**ChEMBL ID:** {chembl_id}")
                else:
                    st.warning("No compounds found. Try a different search term.")
        
        # Formulation Recommendation: search by SMILES
        with tab2:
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
                        st.markdown("---")
                        col1, col2 = st.columns([1, 1])
                        
                        with col1:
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
                                width=500
                            )
                            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
                        
                        with col2:
                            st.subheader("📊 Molecular Properties")
                            properties = extract_chembl_properties(compound_details)
                            
                            if properties:
                                display_props = {k: v for k, v in properties.items() if k != "image_url"}
                                prop_df = pd.DataFrame(list(display_props.items()), columns=["Property", "Value"])
                                st.table(prop_df)
                                
                                lipinski_check = get_lipinski_compliance(properties)
                                if lipinski_check:
                                    st.markdown("---")
                                    if lipinski_check["passes"]:
                                        st.success(f"✅ Passes Lipinski's Rule of 5 ({lipinski_check['violations']} violation(s))")
                                    else:
                                        st.warning(f"⚠️ Violates Lipinski's Rule of 5 ({lipinski_check['violations']} violation(s))")
                                    
                                    st.write(f"**Issues:** {', '.join(lipinski_check['issues'])}")
                            else:
                                st.warning("No properties available for this compound")

                        st.markdown("---")
                        st.subheader("🔍 Molecular Similarity")
                        selected_smiles = extract_compound_smiles(compound_details, selected_compound.get("smiles"))
                        similarity_context = (chembl_id, selected_smiles)
                        has_similarity_result = st.session_state.get("similarity_context") == similarity_context
                        similar_products = st.session_state.get("similarity_results") if has_similarity_result else None
                        if similar_products is not None:
                            st.dataframe(
                                similar_products[["drug_substance", "product_name", "formulation_type", "excipients", "tanimoto_similarity"]].rename(
                                    columns={
                                        "drug_substance": "Drug Substance",
                                        "product_name": "Product",
                                        "formulation_type": "Formulation Type",
                                        "excipients": "Excipients",
                                        "tanimoto_similarity": "Similarity",
                                    }
                                ),
                                use_container_width=True,
                                hide_index=True,
                            )
                        elif has_similarity_result:
                            st.warning("No comparable product structures were found for this molecule.")
                        else:
                            if RDKIT_AVAILABLE:
                                st.info("Click 'Run Similarity Test' to compare this molecule against the product database.")
                            else:
                                st.info("Install RDKit to enable Tanimoto similarity calculations.")

                        similarity_button_key = f"run_similarity_{chembl_id}_{pref_name}_{abs(hash(smiles_input or 'default'))}"
                        if st.button("Run Similarity Test", key=similarity_button_key):
                            st.session_state["similarity_context"] = similarity_context
                            st.session_state["similarity_results"] = get_top_similar_products(selected_smiles, top_n=10)
                            st.rerun()

                        st.markdown("---")
                        st.write(f"**Drug Name:** {pref_name}")
                        st.write(f"**ChEMBL ID:** {chembl_id}")
                else:
                    st.warning("No compounds found for this SMILES string. Try a different structure.")

    # Formulation Design tab
    def formulation_design():
        return

    # Main app tab navigation
    with st.container(horizontal=True, key="main_navigation"):
        if st.button("Home", icon=":material/home:", help="Home", key="home_navigation", width=100):
            st.session_state.active_tab = "home"
        if st.button("Approved Product Database", width="stretch"):
            st.session_state.active_tab = "drug_products"
        if st.button("Formulation Recommendation", width="stretch"):
            st.session_state.active_tab = "formulation_recommendation"
        if st.button("Formulation Design", width="stretch"):
            st.session_state.active_tab = "association_rules"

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
        explore_rules()

    st.markdown("""
        Please note that the data shown in on this page may not be up to date, and should therefore not
        be used for clinical decision-making.
        """)

if __name__ == "__main__":
    main()

    # Background color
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
