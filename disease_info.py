"""
Structured Plant Disease Knowledge Base.

Covers all 15 classes in Kaggle's `emmarex/plantdisease` PlantVillage subset
as well as the additional 23 classes in the full 38-class PlantVillage dataset.
Treatment recommendations are strictly educational agricultural guidance.
"""

import re
from typing import Dict, List


def _entry(
    plant: str,
    disease: str,
    is_healthy: bool,
    symptoms: List[str],
    causes: List[str],
    prevention: List[str],
    treatment: List[str],
) -> Dict:
    return {
        "plant": plant,
        "disease": disease,
        "status": "Healthy" if is_healthy else "Diseased",
        "is_healthy": is_healthy,
        "symptoms": symptoms,
        "causes": causes,
        "prevention": prevention,
        "treatment": treatment,
    }


def _normalize_key(raw: str) -> str:
    """Normalize folder names like 'Pepper__bell___Bacterial_spot' for reliable lookup."""
    return re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")


RAW_DISEASE_DB: Dict[str, Dict] = {
    # --- PEPPER BELL ---
    "pepper_bell_bacterial_spot": _entry(
        "Bell Pepper",
        "Bacterial Spot",
        False,
        [
            "Small, water-soaked circular spots on lower leaves that turn dark brown to black.",
            "Lesions may develop yellow halos and a greasy appearance in humid weather.",
            "Severe infection causes leaf yellowing, premature defoliation, and raised scabby spots on fruit.",
        ],
        [
            "Bacterium Xanthomonas campestris pv. vesicatoria (and related Xanthomonas spp.).",
            "Spread via splashing rain, overhead irrigation, contaminated seeds, or infected plant debris.",
            "Favored by warm temperatures (24–30 °C) and prolonged leaf wetness.",
        ],
        [
            "Use certified disease-free seeds or hot-water-treated seeds.",
            "Avoid overhead watering; use drip irrigation to keep foliage dry.",
            "Practice 2–3 year crop rotation away from solanaceous crops (pepper, tomato).",
            "Sanitize tools and avoid working in fields when foliage is wet.",
        ],
        [
            "Remove and destroy heavily infected leaves or plants to limit spread.",
            "Educational guidance: Copper-based bactericides (often combined with mancozeb) are commonly used in agricultural extensions to slow bacterial spread when applied preventatively.",
            "Consult a local agricultural extension officer for region-approved bactericide schedules.",
        ],
    ),
    "pepper_bell_healthy": _entry(
        "Bell Pepper",
        "Healthy",
        True,
        [
            "Uniformly vibrant green foliage with smooth, firm leaf margins.",
            "No necrotic spots, water-soaked lesions, curling, or chlorotic halos.",
        ],
        [
            "Optimal soil moisture, balanced nutrition, and absence of foliar pathogens.",
        ],
        [
            "Maintain consistent drip irrigation and well-drained soil.",
            "Inspect leaves weekly for early signs of pests or spots.",
            "Ensure adequate plant spacing for good airflow.",
        ],
        [
            "No chemical treatment required. Continue standard good agricultural practices (GAP).",
        ],
    ),
    # --- POTATO ---
    "potato_early_blight": _entry(
        "Potato",
        "Early Blight",
        False,
        [
            "Dark brown to black lesions with characteristic concentric rings ('target-board' pattern).",
            "Yellowing (chlorosis) of tissue surrounding the lesions on older, lower leaves first.",
            "Leaves eventually wither and drop, reducing tuber yield.",
        ],
        [
            "Fungus Alternaria solani.",
            "Overwinters in infected crop residue, soil, and volunteer potato/tomato plants.",
            "Thrives in warm temperatures (24–29 °C) alternating with dew or high humidity.",
        ],
        [
            "Rotate crops with non-solanaceous plants (e.g., grains or legumes) for 2–3 years.",
            "Remove and destroy post-harvest plant debris.",
            "Maintain adequate nitrogen and potassium fertility to reduce plant stress.",
        ],
        [
            "Prune lower infected leaves early to improve canopy airflow.",
            "Educational guidance: Protectant fungicides such as chlorothalonil or mancozeb are standard agricultural options for managing Alternaria outbreaks.",
            "Always follow local agricultural extension labels and pre-harvest intervals.",
        ],
    ),
    "potato_late_blight": _entry(
        "Potato",
        "Late Blight",
        False,
        [
            "Irregular, water-soaked pale-green to dark-brown blotches starting at leaf tips or margins.",
            "White, cottony/velvety mold growth visible on the underside of leaves in humid mornings.",
            "Rapid tissue collapse accompanied by a distinct musty odor.",
        ],
        [
            "Oomycete pathogen Phytophthora infestans.",
            "Spread rapidly by wind-borne sporangia during cool (15–22 °C), wet, and foggy weather.",
            "Survives in infected seed tubers and cull piles.",
        ],
        [
            "Plant certified disease-free seed tubers and resistant potato varieties.",
            "Destroy cull piles and volunteer potato plants before the growing season.",
            "Avoid overhead irrigation late in the day.",
        ],
        [
            "Promptly rogue out and bag infected plants to prevent epidemic spread.",
            "Educational guidance: Oomycete-specific fungicides (e.g., copper-based sprays or systemic active ingredients recommended by local extension services) are typically applied before wet weather.",
            "Monitor nearby tomato crops as Phytophthora infestans affects both.",
        ],
    ),
    "potato_healthy": _entry(
        "Potato",
        "Healthy",
        True,
        [
            "Lush, compound green leaves free of concentric rings or water-soaked lesions.",
            "Sturdy stems and vigorous canopy growth.",
        ],
        [
            "Balanced fertilization, healthy seed tubers, and effective moisture management.",
        ],
        [
            "Hill soil around stems properly and maintain weed-free rows.",
            "Continue regular scouting, especially after cool, rainy periods.",
        ],
        [
            "No treatment needed. Maintain preventative scouting and balanced nutrition.",
        ],
    ),
    # --- TOMATO ---
    "tomato_bacterial_spot": _entry(
        "Tomato",
        "Bacterial Spot",
        False,
        [
            "Small, dark, water-soaked spots on leaves that become angular and greasy.",
            "Centers of older lesions may dry out and tear, giving a shot-hole appearance.",
            "Raised, scabby dark spots may also appear on green fruit.",
        ],
        [
            "Xanthomonas species (X. vesicatoria, X. perforans, X. gardneri, X. euvesicatoria).",
            "Introduced via contaminated seeds/transplants and spread by rain splash.",
        ],
        [
            "Use disease-free transplants and sanitized greenhouse trays.",
            "Water at the base of plants using drip irrigation.",
            "Rotate tomatoes out of affected beds for at least 2–3 years.",
        ],
        [
            "Remove severely affected lower leaves when foliage is dry.",
            "Educational guidance: Fixed copper sprays are commonly used in integrated pest management to suppress bacterial spread; consult local extension guidelines.",
        ],
    ),
    "tomato_early_blight": _entry(
        "Tomato",
        "Early Blight",
        False,
        [
            "Circular dark-brown spots with concentric bullseye rings on older lower leaves.",
            "Yellow halo around spots leading to progressive upward defoliation.",
            "Sunken dark lesions may appear on stems and near the fruit calyx.",
        ],
        [
            "Fungus Alternaria solani (and Alternaria tomatophila).",
            "Favored by warm, humid weather and plants stressed by heavy fruit load or low nitrogen.",
        ],
        [
            "Stake and prune tomatoes to keep lower leaves off the soil and improve airflow.",
            "Apply organic mulch around the base to block soil-splash spores.",
            "Practice crop rotation and remove all crop debris after harvest.",
        ],
        [
            "Clip and discard infected lower leaves safely away from the garden.",
            "Educational guidance: Fungicides containing chlorothalonil, copper, or Bacillus subtilis are commonly recommended for early-stage management.",
        ],
    ),
    "tomato_late_blight": _entry(
        "Tomato",
        "Late Blight",
        False,
        [
            "Large, irregular greenish-black water-soaked patches on leaves and stems.",
            "White powdery/fuzzy sporulation on leaf undersides under high humidity.",
            "Rapid browning and shriveling of foliage and firm, dark brown fruit rot.",
        ],
        [
            "Oomycete Phytophthora infestans.",
            "Spreads explosively via airborne spores in cool, wet, overcast conditions.",
        ],
        [
            "Select late-blight-resistant tomato cultivars where available.",
            "Ensure wide plant spacing and avoid wetting foliage.",
            "Scout regularly during cool, rainy weather.",
        ],
        [
            "Immediately remove and bag infected plants (do not compost) to protect neighboring crops.",
            "Educational guidance: Agricultural extensions recommend preventative protectant or oomycete-targeted fungicides when regional blight alerts are active.",
        ],
    ),
    "tomato_leaf_mold": _entry(
        "Tomato",
        "Leaf Mold",
        False,
        [
            "Pale green or yellowish spots on the upper leaf surface.",
            "Olive-green to grayish-purple velvety mold growth directly underneath on the lower leaf surface.",
            "Leaves curl, wither, and drop prematurely.",
        ],
        [
            "Fungus Passalora fulva (formerly Fulvia fulva).",
            "Very common in greenhouses, polyhouses, and high-humidity (>85%) environments.",
        ],
        [
            "Improve greenhouse ventilation and reduce relative humidity below 85%.",
            "Space plants adequately and prune suckers for air circulation.",
            "Grow resistant tomato varieties.",
        ],
        [
            "Remove infected lower leaves and increase airflow immediately.",
            "Educational guidance: Copper-based or sulfur/chlorothalonil fungicides approved for protected cultivation may help curb spread when combined with humidity control.",
        ],
    ),
    "tomato_septoria_leaf_spot": _entry(
        "Tomato",
        "Septoria Leaf Spot",
        False,
        [
            "Numerous small (2–3 mm) circular spots with dark brown borders and tan/gray centers.",
            "Tiny black speck-like fruiting bodies (pycnidia) visible in the center of mature spots.",
            "Starts on lower leaves and progresses upward, causing severe defoliation.",
        ],
        [
            "Fungus Septoria lycopersici.",
            "Overwinters on solanaceous weeds (e.g., horsenettle) and tomato debris; spread by splashing water.",
        ],
        [
            "Mulch soil surface and water at the root zone only.",
            "Control solanaceous weeds and rotate crops every 2–3 years.",
            "Sanitize tomato cages and stakes between seasons.",
        ],
        [
            "Remove infected lower leaves promptly.",
            "Educational guidance: Protectant fungicides (such as chlorothalonil or copper-based products) are standard educational recommendations for slowing upward progression.",
        ],
    ),
    "tomato_spider_mites_two_spotted_spider_mite": _entry(
        "Tomato",
        "Two-Spotted Spider Mite",
        False,
        [
            "Fine yellow or white stippling (tiny pinprick dots) across upper leaf surfaces.",
            "Leaves take on a bronzed, dry, or scorched appearance.",
            "Fine silken webbing visible on leaf undersides and growing tips in heavy infestations.",
        ],
        [
            "Arachnid pest Tetranychus urticae (Two-spotted spider mite).",
            "Thrives in hot, dry, dusty conditions and reproduces rapidly.",
        ],
        [
            "Maintain adequate soil moisture to prevent drought stress.",
            "Control dust around rows and encourage natural predators (e.g., predatory mites, ladybugs).",
            "Avoid broad-spectrum insecticides that kill beneficial mite predators.",
        ],
        [
            "Spray leaf undersides with a strong stream of water to dislodge mites.",
            "Educational guidance: Insecticidal soaps, horticultural oils (such as neem oil), or targeted miticides are commonly used in IPM programs; test on a few leaves first.",
        ],
    ),
    "tomato_target_spot": _entry(
        "Tomato",
        "Target Spot",
        False,
        [
            "Small, pinpoint water-soaked spots that expand into circular brown lesions with subtle concentric rings.",
            "Lesions may coalesce into large blighted areas, causing leaf yellowing and drop.",
        ],
        [
            "Fungus Corynespora cassiicola.",
            "Favored by warm temperatures (20–30 °C) and extended leaf wetness.",
        ],
        [
            "Improve canopy airflow through pruning and proper spacing.",
            "Avoid overhead irrigation and remove post-harvest plant residues.",
        ],
        [
            "Remove badly affected lower foliage.",
            "Educational guidance: Broad-spectrum protectant fungicides recommended by local agricultural extensions can help protect new growth.",
        ],
    ),
    "tomato_tomato_yellowleaf_curl_virus": _entry(
        "Tomato",
        "Tomato Yellow Leaf Curl Virus (TYLCV)",
        False,
        [
            "Upward cupping and curling of young leaves.",
            "Pronounced yellowing (chlorosis) along leaf margins and between veins.",
            "Stunted plant growth, bushy appearance, and severe flower/fruit drop.",
        ],
        [
            "Begomovirus (Tomato yellow leaf curl virus).",
            "Transmitted persistently by the silverleaf whitefly (Bemisia tabaci).",
        ],
        [
            "Use TYLCV-resistant tomato varieties.",
            "Install fine-mesh insect netting in nurseries and use yellow sticky traps to monitor whiteflies.",
            "Control whiteflies and remove infected weeds around the field.",
        ],
        [
            "There is no chemical cure for viral infections in plants.",
            "Rogue out (remove and destroy) infected plants early to prevent whiteflies from spreading the virus to healthy plants.",
            "Manage whitefly vectors using neem-based sprays or extension-approved insecticides.",
        ],
    ),
    "tomato_tomato_mosaic_virus": _entry(
        "Tomato",
        "Tomato Mosaic Virus (ToMV)",
        False,
        [
            "Light and dark green mottled or mosaic patterns on leaves.",
            "Leaf distortion, narrowing ('fern-leaf' appearance), and occasional necrotic streaks.",
            "Stunted growth and uneven fruit ripening.",
        ],
        [
            "Tobamovirus (Tomato mosaic virus).",
            "Highly stable virus spread mechanically via hands, tools, clothing, and contaminated seeds.",
        ],
        [
            "Use certified virus-free seeds and resistant cultivars.",
            "Wash hands with soap/milk-water and disinfect pruning tools (e.g., 10% bleach or trisodium phosphate) between plants.",
            "Avoid tobacco use near tomato plants (related tobamoviruses can cross-infect).",
        ],
        [
            "No chemical cure exists for plant viruses.",
            "Remove and destroy infected plants carefully without brushing against healthy neighbors.",
        ],
    ),
    "tomato_healthy": _entry(
        "Tomato",
        "Healthy",
        True,
        [
            "Deep green, well-formed compound leaves without spots, mottling, or curling.",
            "Vigorous stems and normal leaf turgor.",
        ],
        [
            "Proper sunlight, balanced nutrients, and good air circulation.",
        ],
        [
            "Continue drip irrigation, mulching, and weekly pest/disease scouting.",
        ],
        [
            "No treatment required. Maintain regular preventive care.",
        ],
    ),
    # --- ADDITIONAL FULL PLANTVILLAGE CLASSES ---
    "apple_apple_scab": _entry(
        "Apple", "Apple Scab", False,
        ["Olive-green to dark brown velvety spots on leaves and fruit.", "Infected leaves may yellow and drop early."],
        ["Fungus Venturia inaequalis; spreads via spring rains from fallen leaves."],
        ["Rake and destroy fallen autumn leaves.", "Prune canopy for airflow and plant scab-resistant cultivars."],
        ["Educational guidance: Preventative protectant fungicides (e.g., captan or sulfur) are typically timed from bud break through early summer."],
    ),
    "apple_black_rot": _entry(
        "Apple", "Black Rot", False,
        ["Purple specks on leaves enlarging into circular brown 'frogeye' lesions.", "Dark, firm rot on fruit."],
        ["Fungus Botryosphaeria obtusa; overwinters in mummified fruit and dead bark."],
        ["Prune out dead wood and remove mummified fruits from trees."],
        ["Educational guidance: Sanitation combined with extension-recommended orchard fungicides during early season."],
    ),
    "apple_cedar_apple_rust": _entry(
        "Apple", "Cedar Apple Rust", False,
        ["Bright yellow-orange spots on upper leaf surfaces with tiny black dots.", "Tube-like projections on leaf undersides."],
        ["Fungus Gymnosporangium juniperi-virginianae; requires both apple and eastern red cedar hosts."],
        ["Remove nearby juniper/cedar galls if practical and plant resistant apple varieties."],
        ["Educational guidance: Apply protective orchard fungicides at pink-bud through petal-fall stages if disease pressure is high."],
    ),
    "apple_healthy": _entry(
        "Apple", "Healthy", True,
        ["Clean, dark-green serrated leaves with no rust, scab, or frogeye lesions."],
        ["Healthy orchard management and balanced nutrition."],
        ["Continue seasonal pruning and orchard floor sanitation."],
        ["No treatment required."],
    ),
    "corn_maize_cercospora_leaf_spot_gray_leaf_spot": _entry(
        "Corn (Maize)", "Gray Leaf Spot", False,
        ["Rectangular, tan-to-gray lesions bounded by parallel leaf veins."],
        ["Fungus Cercospora zeae-maydis; favored by warm, humid weather and continuous corn cropping."],
        ["Rotate crops, manage surface residue, and select resistant hybrids."],
        ["Educational guidance: Foliar fungicides may be warranted in high-value or susceptible hybrids around tasseling."],
    ),
    "corn_maize_common_rust": _entry(
        "Corn (Maize)", "Common Rust", False,
        ["Cinnamon-brown, powdery pustules scattered on both upper and lower leaf surfaces."],
        ["Fungus Puccinia sorghi; wind-borne spores thriving in cool-to-moderate humid weather."],
        ["Plant rust-resistant corn hybrids."],
        ["Educational guidance: Usually minor; fungicide intervention is only considered for susceptible sweet corn."],
    ),
    "corn_maize_northern_leaf_blight": _entry(
        "Corn (Maize)", "Northern Leaf Blight", False,
        ["Long, elliptical, grayish-green to tan 'cigar-shaped' lesions on leaves."],
        ["Fungus Exserohilum turcicum; favored by moderate temperatures and heavy dew."],
        ["Use resistant hybrids and rotate out of corn."],
        ["Educational guidance: Timely foliar fungicide application at silking if lesions reach upper canopy."],
    ),
    "corn_maize_healthy": _entry(
        "Corn (Maize)", "Healthy", True,
        ["Broad, vibrant green leaves with intact margins and no necrotic streaks."],
        ["Optimal soil fertility and disease-free growth."],
        ["Maintain balanced nitrogen and regular field scouting."],
        ["No treatment required."],
    ),
    "grape_black_rot": _entry(
        "Grape", "Black Rot", False,
        ["Reddish-brown circular leaf spots with dark borders and tiny black pycnidia.", "Shriveled, black mummified berries."],
        ["Fungus Guignardia bidwellii; overwinters in mummified berries and canes."],
        ["Remove mummies during winter pruning and maintain open canopy airflow."],
        ["Educational guidance: Protective vineyard fungicides from shoot growth through veraison."],
    ),
    "grape_esca_black_measles": _entry(
        "Grape", "Esca (Black Measles)", False,
        ["Interveinal 'tiger-stripe' yellowing and scorching on leaves; dark spots on berries."],
        ["Complex of wood-rotting fungi (Phaeomoniella, Phaeoacremonium, Fomitiporia) entering pruning wounds."],
        ["Prune during dry weather and protect large pruning wounds."],
        ["Remove severely affected cordons/vines; no curative chemical spray exists for internal wood infection."],
    ),
    "grape_leaf_blight_isariopsis_leaf_spot": _entry(
        "Grape", "Leaf Blight (Isariopsis Leaf Spot)", False,
        ["Irregular dark-brown to reddish blotches that coalesce and cause early leaf drop."],
        ["Fungus Pseudocercospora vitis; favored by warm, wet late-season weather."],
        ["Improve vineyard airflow and clean up fallen leaves."],
        ["Educational guidance: Copper or standard vineyard protectant fungicides if outbreaks occur early."],
    ),
    "grape_healthy": _entry(
        "Grape", "Healthy", True,
        ["Uniform green lobed leaves free of necrotic blotches or interveinal striping."],
        ["Good canopy management and balanced vineyard care."],
        ["Continue routine pruning and scouting."],
        ["No treatment required."],
    ),
}

NORMALIZED_DB: Dict[str, Dict] = {
    _normalize_key(k): v for k, v in RAW_DISEASE_DB.items()
}


def parse_class_name_fallback(class_name: str) -> Dict:
    """Gracefully parse any PlantVillage class label not explicitly in RAW_DISEASE_DB."""
    if "___" in class_name:
        plant_raw, disease_raw = class_name.split("___", 1)
    elif "__" in class_name:
        plant_raw, disease_raw = class_name.split("__", 1)
    elif "_" in class_name:
        plant_raw, disease_raw = class_name.split("_", 1)
    else:
        plant_raw, disease_raw = "Unknown Plant", class_name

    plant = plant_raw.replace("_", " ").strip().title()
    disease = disease_raw.replace("_", " ").strip().title()
    is_healthy = "healthy" in disease.lower()

    if is_healthy:
        return _entry(
            plant,
            "Healthy",
            True,
            ["Foliage appears healthy with uniform green coloration and no visible lesions."],
            ["Optimal growing conditions and absence of visible foliar disease."],
            ["Continue balanced watering, nutrition, and regular scouting."],
            ["No treatment required."],
        )

    return _entry(
        plant,
        disease,
        False,
        [f"Visual leaf abnormalities consistent with {disease} on {plant}."],
        ["Pathogenic infection or pest stress (refer to local agricultural extension diagnostics)."],
        [
            "Isolate affected plants, avoid overhead watering, and sanitize gardening tools.",
            "Practice crop rotation and remove heavily infected plant debris.",
        ],
        [
            "Remove severely affected leaves and consult a local agricultural extension specialist for targeted management.",
        ],
    )


def get_disease_info(class_name: str) -> Dict:
    """Retrieve structured disease information for a given dataset class name."""
    norm = _normalize_key(class_name)
    if norm in NORMALIZED_DB:
        return {**NORMALIZED_DB[norm], "class_name": class_name}
    return {**parse_class_name_fallback(class_name), "class_name": class_name}


def list_supported_diseases(class_names: List[str] = None) -> List[Dict]:
    """Return structured disease entries for active model classes or default PlantVillage classes."""
    if class_names:
        return [get_disease_info(c) for c in class_names]
    # Default: show the 15 emmarex/plantdisease classes first
    default_keys = [
        "Pepper__bell___Bacterial_spot",
        "Pepper__bell___healthy",
        "Potato___Early_blight",
        "Potato___Late_blight",
        "Potato___healthy",
        "Tomato_Bacterial_spot",
        "Tomato_Early_blight",
        "Tomato_Late_blight",
        "Tomato_Leaf_Mold",
        "Tomato_Septoria_leaf_spot",
        "Tomato_Spider_mites_Two_spotted_spider_mite",
        "Tomato__Target_Spot",
        "Tomato__Tomato_YellowLeaf__Curl_Virus",
        "Tomato__Tomato_mosaic_virus",
        "Tomato_healthy",
    ]
    return [get_disease_info(k) for k in default_keys]
