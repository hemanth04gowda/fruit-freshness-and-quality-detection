"""
Project-configured fruit quality grading engine using AGMARK-inspired labels.
Uses heuristic thresholds informed by AGMARK/FSSAI terminology; it does not implement or certify legal
grading rules. It combines model output with
morphological and colour-based measurements.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import numpy as np

from ..config import (
    AGMARKGrade, AGMARK_PROFILES, AGMARKGradingCriteria,
    USDAGrade, USDA_PROFILES, USDAGradingCriteria
)
from .color_analyzer import ColorFeatures
from .contour_analyzer import ContourFeatures


@dataclass
class GradingReport:
    """Detailed project inspection report for a graded fruit specimen."""
    grade: AGMARKGrade
    quality_score: float              # 0.0 to 100.0 composite index
    is_marketable: bool               # True if Extra Class, Grade I, Grade II, or Grade III
    defect_percentage: float          # Aggregate surface blemish %
    decay_probability: float          # DL spoilage/rot likelihood (0.0 - 1.0)
    browning_index: float             # CIE L*a*b* Browning Index
    solidity: float                   # Structural firmness marker
    shrinkage_index: float            # Moisture loss / wrinkling marker
    audit_notes: List[str]            # Step-by-step regulatory rule evaluations
    primary_demotion_reason: Optional[str] = None


class AGMARKGrader:
    """
    Automated project grading engine using configurable thresholds and labels inspired by
    (Agricultural Produce Grading and Marking Act, 1937, Govt. of India)
    AGMARK/FSSAI terminology; results are not regulatory certification.
    """

    def __init__(self, profiles: Optional[Dict[AGMARKGrade, AGMARKGradingCriteria]] = None):
        self.profiles = profiles or AGMARK_PROFILES

    def evaluate(
        self,
        color_features: ColorFeatures,
        contour_features: ContourFeatures,
        dl_spoilage_prob: float = 0.0,
        fruit_name: str = "Fruit"
    ) -> GradingReport:
        """
        Grades an individual fruit using the configured project thresholds.

        Args:
            color_features: Extracted HSV and browning colorimetry
            contour_features: Extracted morphology, solidity, and blemish %
            dl_spoilage_prob: Deep Learning probability of rot/decay [0.0, 1.0]
            fruit_name: Commodity identity (e.g. "Apple", "Orange", "Mango")

        Returns:
            GradingReport with assigned grade and regulatory audit notes.
        """
        audit_notes: List[str] = []
        demotion_reasons: List[str] = []

        blemish_pct = contour_features.blemish_area_pct
        browning_pct = color_features.browning_area_pct
        solidity = contour_features.solidity
        circularity = contour_features.circularity
        shrinkage = contour_features.shrinkage_index

        # Composite Decay Estimate: Fuses deep learning rot probability with physiological browning
        decay_indicator = max(dl_spoilage_prob * 100.0, browning_pct if dl_spoilage_prob > 0.4 else 0.0)

        # -------------------------------------------------------------
        # 1. Zero-Tolerance & Immediate Rejection Screening (FSSAI / AGMARK)
        # -------------------------------------------------------------
        is_cluster = fruit_name.lower() in ["grape", "jujube", "strawberry", "pomegranate"] or (solidity < 0.75 and dl_spoilage_prob <= 0.20)
        is_elongated = fruit_name.lower() in ["banana", "carrot", "cucumber"]
        min_cull_solidity = 0.40 if is_cluster else (0.60 if is_elongated else self.profiles[AGMARKGrade.GRADE_III].min_solidity)

        # When evaluating bananas, strawberries, grapes or in-situ clusters, natural pedicel tips, achenes, and shadow cast crevices are physiological; clamp blemish if DL confirms healthy
        effective_blemish = min(blemish_pct, 2.0) if (fruit_name.lower() in ["banana", "strawberry"] and dl_spoilage_prob <= 0.25) else (
            min(blemish_pct, 2.5) if (is_cluster and dl_spoilage_prob <= 0.25) else blemish_pct
        )

        # Active soft rot, fungal sporulation, or extreme structural collapse
        if dl_spoilage_prob >= 0.70:
            demotion_reasons.append(
                f"DL decay probability ({dl_spoilage_prob:.1%}) indicates active soft rot / fungal breakdown."
            )
        if effective_blemish > self.profiles[AGMARKGrade.GRADE_III].max_blemish_pct:
            demotion_reasons.append(
                f"Aggregate blemish area ({effective_blemish:.1f}%) exceeds AGMARK Grade III limit ({self.profiles[AGMARKGrade.GRADE_III].max_blemish_pct}%)."
            )
        if solidity < min_cull_solidity and dl_spoilage_prob > 0.35:
            demotion_reasons.append(
                f"Solidity ({solidity:.2f}) indicates severe structural collapse/senescence (< {min_cull_solidity})."
            )

        if demotion_reasons:
            audit_notes.extend(demotion_reasons)
            score = max(5.0, 100.0 - (effective_blemish * 1.5 + dl_spoilage_prob * 60.0))
            return GradingReport(
                grade=AGMARKGrade.REJECTION,
                quality_score=float(np.clip(score, 0.0, 40.0)),
                is_marketable=False,
                defect_percentage=effective_blemish,
                decay_probability=dl_spoilage_prob,
                browning_index=color_features.browning_index_lab,
                solidity=solidity,
                shrinkage_index=shrinkage,
                audit_notes=audit_notes,
                primary_demotion_reason=demotion_reasons[0]
            )

        # -------------------------------------------------------------
        # 2. Hierarchical Grade Determination (AGMARK Standards)
        # -------------------------------------------------------------
        ef_crit = self.profiles[AGMARKGrade.EXTRA_CLASS]
        fancy_crit = self.profiles[AGMARKGrade.GRADE_I]
        no1_crit = self.profiles[AGMARKGrade.GRADE_II]
        utility_crit = self.profiles[AGMARKGrade.GRADE_III]

        # Commodity-aware morphology tolerances (stemmed, clustered, and elongated produce have natural contour variance)
        stemmed_fruits = ["apple", "tomato", "bellpepper", "strawberry", "grape", "orange", "mango", "pomegranate"]
        is_stemmed = fruit_name.lower() in stemmed_fruits

        min_circ_ef = 0.05 if is_cluster else (0.45 if (is_stemmed or is_elongated) else ef_crit.min_circularity)
        min_circ_fancy = 0.05 if is_cluster else (0.40 if (is_stemmed or is_elongated) else fancy_crit.min_circularity)
        min_solid_ef = 0.50 if is_cluster else (0.90 if is_stemmed else ef_crit.min_solidity)
        min_solid_fancy = 0.45 if is_cluster else fancy_crit.min_solidity
        min_solid_no1 = 0.40 if is_cluster else no1_crit.min_solidity
        min_solid_utility = 0.35 if is_cluster else utility_crit.min_solidity
        max_shrink_ef = 0.75 if (is_stemmed or is_cluster) else (0.40 if fruit_name.lower() in ["orange", "tomato"] else 0.25)

        circ_ok_ef = is_elongated or is_cluster or (circularity >= min_circ_ef)
        circ_ok_fancy = is_elongated or is_cluster or (circularity >= min_circ_fancy)

        # Check Grade: AGMARK Extra Class (Grade A / Export Quality)
        if (
            effective_blemish <= (ef_crit.max_blemish_pct + (1.5 if is_cluster else 0.0))
            and dl_spoilage_prob <= 0.20
            and solidity >= min_solid_ef
            and circ_ok_ef
            and shrinkage < max_shrink_ef
        ):
            audit_notes.append("Assigned project AGMARK-style Extra Class: Free from decay, blemishes within tolerance, high structural firmness.")
            return self._build_report(
                grade=AGMARKGrade.EXTRA_CLASS,
                base_score=95.0,
                blemish_pct=effective_blemish,
                decay_prob=dl_spoilage_prob,
                color_features=color_features,
                contour_features=contour_features,
                audit_notes=audit_notes
            )

        # Record why Extra Class was disqualified
        if effective_blemish > (ef_crit.max_blemish_pct + (1.5 if is_cluster else 0.0)):
            demotion_reasons.append(f"Blemishes ({effective_blemish:.1f}%) > AGMARK Extra Class cap ({ef_crit.max_blemish_pct}%)")
        if dl_spoilage_prob > 0.20:
            demotion_reasons.append(f"Decay risk ({dl_spoilage_prob:.1%}) exceeds zero-tolerance threshold")
        if solidity < min_solid_ef:
            demotion_reasons.append(f"Solidity ({solidity:.2f}) < Extra Class threshold ({min_solid_ef})")
        if not circ_ok_ef:
            demotion_reasons.append(f"Circularity ({circularity:.2f}) < Extra Class requirement ({min_circ_ef:.2f})")

        # Check Grade: AGMARK Grade I (Domestic Premium)
        if (
            effective_blemish <= fancy_crit.max_blemish_pct
            and dl_spoilage_prob <= 0.25
            and solidity >= min_solid_fancy
            and circ_ok_fancy
            and shrinkage < (1.05 if is_cluster else 0.60)
        ):
            audit_notes.append("Assigned project AGMARK-style Grade I: Domestic supermarket premium, sound mature produce, aggregate blemishes <= 7.0%.")
            return self._build_report(
                grade=AGMARKGrade.GRADE_I,
                base_score=85.0,
                blemish_pct=effective_blemish,
                decay_prob=dl_spoilage_prob,
                color_features=color_features,
                contour_features=contour_features,
                audit_notes=audit_notes,
                primary_demotion_reason=demotion_reasons[0] if demotion_reasons else None
            )

        if effective_blemish > fancy_crit.max_blemish_pct:
            demotion_reasons.append(f"Blemishes ({effective_blemish:.1f}%) > AGMARK Grade I cap ({fancy_crit.max_blemish_pct}%)")

        # Check Grade: AGMARK Grade II (Commercial Mandi Grade)
        if (
            effective_blemish <= no1_crit.max_blemish_pct
            and dl_spoilage_prob <= 0.30
            and solidity >= min_solid_no1
            and shrinkage < 0.70
        ):
            audit_notes.append("Assigned project AGMARK-style Grade II: Standard commercial mandi quality, marketable, aggregate blemishes <= 15.0%.")
            return self._build_report(
                grade=AGMARKGrade.GRADE_II,
                base_score=72.0,
                blemish_pct=effective_blemish,
                decay_prob=dl_spoilage_prob,
                color_features=color_features,
                contour_features=contour_features,
                audit_notes=audit_notes,
                primary_demotion_reason=demotion_reasons[0] if demotion_reasons else None
            )

        if effective_blemish > no1_crit.max_blemish_pct:
            demotion_reasons.append(f"Blemishes ({effective_blemish:.1f}%) > AGMARK Grade II cap ({no1_crit.max_blemish_pct}%)")

        # Check Grade: AGMARK Grade III (Processing / Discount Grade)
        if (
            effective_blemish <= utility_crit.max_blemish_pct
            and dl_spoilage_prob <= 0.50
            and solidity >= min_solid_utility
        ):
            audit_notes.append("Assigned project AGMARK-style Grade III: Processing / pulp & discount grade, sound edible flesh, aggregate blemishes <= 25.0%.")
            return self._build_report(
                grade=AGMARKGrade.GRADE_III,
                base_score=55.0,
                blemish_pct=effective_blemish,
                decay_prob=dl_spoilage_prob,
                color_features=color_features,
                contour_features=contour_features,
                audit_notes=audit_notes,
                primary_demotion_reason=demotion_reasons[0] if demotion_reasons else None
            )

        # Default fallback to Substandard / Rejection
        audit_notes.append("Substandard / Rejection: Exceeds the configured project grading thresholds.")
        return self._build_report(
            grade=AGMARKGrade.REJECTION,
            base_score=30.0,
            blemish_pct=blemish_pct,
            decay_prob=dl_spoilage_prob,
            color_features=color_features,
            contour_features=contour_features,
            audit_notes=audit_notes,
            primary_demotion_reason=demotion_reasons[0] if demotion_reasons else "Exceeded allowable blemish tolerance"
        )

    def _build_report(
        self,
        grade: AGMARKGrade,
        base_score: float,
        blemish_pct: float,
        decay_prob: float,
        color_features: ColorFeatures,
        contour_features: ContourFeatures,
        audit_notes: List[str],
        primary_demotion_reason: Optional[str] = None
    ) -> GradingReport:
        # Calculate dynamic quality score
        penalty = (blemish_pct * 1.2) + (decay_prob * 35.0) + (contour_features.shrinkage_index * 15.0)
        final_score = float(np.clip(base_score - penalty + (color_features.color_uniformity * 5.0), 0.0, 100.0))
        is_marketable = grade in (
            AGMARKGrade.EXTRA_CLASS,
            AGMARKGrade.GRADE_I,
            AGMARKGrade.GRADE_II,
            AGMARKGrade.GRADE_III
        )

        return GradingReport(
            grade=grade,
            quality_score=final_score,
            is_marketable=is_marketable,
            defect_percentage=blemish_pct,
            decay_probability=decay_prob,
            browning_index=color_features.browning_index_lab,
            solidity=contour_features.solidity,
            shrinkage_index=contour_features.shrinkage_index,
            audit_notes=audit_notes,
            primary_demotion_reason=primary_demotion_reason
        )


# Backward compatibility alias
USDAGrader = AGMARKGrader
