# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""MCP public tool schemas for Phytomni agents.

This module defines request models for each public MCP tool and
`PhytomniAgents`, the enum that stores stable tool names and descriptions.
These schemas are the public JSON-schema surface for MCP clients.
"""

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..contracts.claim_evidence import VerificationRequest
from ..contracts.genome_delivery import (
    GenomeDeliveryContractError,
    strip_transport_private_fields,
    verify_mcp_schema_clean,
)
from ..public_agent_catalog import PUBLIC_AGENT_CATALOG
from ..runtime.locale import SupportedLocale

_LOCALE_DESCRIPTION = (
    "Optional natural-language response locale. Allowed values: en-US, "
    "zh-CN."
)


class ChatAgent(BaseModel):
    """Input parameters for general ChatAgent Q&A and file summarization.

    Attributes:
        user_query: User question or instruction for the chat model.
        obs_file_list: Optional OBS paths for uploaded context files.
        locale: Optional response locale (``en-US`` or ``zh-CN``).
    """

    user_query: Annotated[
        str,
        Field(
            description="Full user question or instruction for a general "
            "plant-science answer, explanation, or uploaded-file summary. "
            "Preserve the user's original intent and include any requested "
            "output format.",
        ),
    ]
    obs_file_list: Annotated[
        list[str],
        Field(
            description="OBS paths for optional user-uploaded context files "
            "to summarize or use while answering. Use complete OBS paths "
            "exactly as provided, pass [] when no files are supplied, and do "
            "not invent file paths. Supported file types: PPTX, DOCX, XLSX, "
            "XLS, PDF, Outlook.",
            json_schema_extra={
                "example": [
                    "/obs/phytomni/path/to/document.pdf",
                    "/obs/phytomni/path/to/document.docx",
                ],
                "x-java-default": "new ArrayList<>()",
                "x-csharp-default": "new List<string>()",
            },
        ),
    ]
    locale: Annotated[
        SupportedLocale | None, Field(description=_LOCALE_DESCRIPTION)
    ] = None


class KnowledgeAgent(BaseModel):
    """Input parameters for retrieval-backed KnowledgeAgent answers.

    Attributes:
        user_query: Focused plant-science question requiring evidence.
        obs_file_list: Optional uploaded documents to combine with retrieval.
        locale: Optional response locale (``en-US`` or ``zh-CN``).
    """

    user_query: Annotated[
        str,
        Field(
            description="Focused plant-science question to answer with "
            "retrieved literature, patent, or book evidence. Include key "
            "species, genes, traits, methods, or constraints from the user."
        ),
    ]
    obs_file_list: Annotated[
        list[str],
        Field(
            description="OBS paths for optional user-uploaded documents to "
            "combine with retrieved evidence. Use complete OBS paths exactly "
            "as provided, pass [] when no files are supplied, and do not "
            "invent file paths. Supported file types: PPTX, DOCX, XLSX, XLS, "
            "PDF, Outlook.",
            json_schema_extra={
                "example": [
                    "/obs/phytomni/path/to/document.pdf",
                    "/obs/phytomni/path/to/document.docx",
                ],
                "x-java-default": "new ArrayList<>()",
                "x-csharp-default": "new List<string>()",
            },
        ),
    ]
    locale: Annotated[
        SupportedLocale | None, Field(description=_LOCALE_DESCRIPTION)
    ] = None
    verification: Annotated[
        VerificationRequest | None,
        Field(
            description=(
                "Optional out-of-band C3 claim verification request "
                "(initial auto/all/selected or recheck)."
            )
        ),
    ] = None


class DataAgent(BaseModel):
    """Input parameters for natural-language database querying.

    Attributes:
        user_query: Natural-language database question to convert to SQL.
        locale: Optional response locale (``en-US`` or ``zh-CN``).
    """

    user_query: Annotated[
        str,
        Field(
            description="Natural-language database question that needs "
            "structured SQL-backed results, such as counts, tables, "
            "statistics, rankings, or filtered records. Keep it as a user "
            "question rather than raw SQL, and include species, trait, gene, "
            "or filter constraints when available.",
        ),
    ]
    locale: Annotated[
        SupportedLocale | None, Field(description=_LOCALE_DESCRIPTION)
    ] = None


class DeliveryControlParams(BaseModel):
    """Independent optional delivery and reuse controls for tool calls."""

    model_config = ConfigDict(extra="forbid")

    recompute: bool = Field(
        default=False,
        description=(
            "Skip calculation reuse while preserving replay deduplication "
            "and explicitly authorized inputs."
        ),
    )
    reference_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Explicit authorized delivered artifact ids to bind as "
            "read-only or copied inputs."
        ),
    )
    confirmation_id: str | None = Field(
        default=None,
        description=(
            "Explicit pending continuation confirmation id; does not imply "
            "recompute or stop-late-delivery."
        ),
    )
    stop_pending_late_delivery: bool = Field(
        default=False,
        description=(
            "Stop remaining pending late-delivery grants without altering "
            "prior run status or deleting delivered outputs."
        ),
    )


class AnalystAgent(BaseModel):
    """Input parameters for bioinformatics workflow planning and submission.

    Attributes:
        goal_description: Bioinformatics analysis objective.
        data_list: OBS dataset paths mapped to role descriptions.
        obs_file_list: Optional supporting documents for workflow planning.
        locale: Optional response locale (``en-US`` or ``zh-CN``).
    """

    goal_description: Annotated[
        str,
        Field(
            description=(
                "Bioinformatics analysis objective to plan and submit. "
                "Describe the biological question, desired analysis type, "
                "target organism, comparisons, and expected outputs; put "
                "dataset paths in data_list instead of this text."
            ),
        ),
    ]
    data_list: Annotated[
        dict[str, str],
        Field(
            description="Dictionary of input analysis datasets. Each key must "
            "be a complete OBS path to a data file, and each value must "
            "describe that file's role, format, sequencing or omics type, "
            "organism, sample group or condition, quality notes, and intended "
            "analysis use. Use {} only when the workflow truly has no input "
            "datasets.",
            json_schema_extra={
                "example": {
                    "/obs/phytomni/path/to/reference.fasta": "Reference "
                    "genome assembly for target organism.",
                    "/obs/phytomni/path/to/sequence.fastq": "Illumina WGS "
                    "data, 150bp read, for SNP/InDel detection.",
                },
                "x-java-default": "new HashMap<>()",
                "x-csharp-default": "new Dictionary<string, string>()",
            },
        ),
    ]
    obs_file_list: Annotated[
        list[str],
        Field(
            description="OBS paths for optional supporting documents, such as "
            "protocols, papers, or requirement files, that provide context "
            "for workflow planning. Do not duplicate raw analysis datasets "
            "already listed in data_list. Pass [] when no files are supplied.",
            json_schema_extra={
                "example": [
                    "/obs/phytomni/path/to/document.pdf",
                    "/obs/phytomni/path/to/document.docx",
                ],
                "x-java-default": "new ArrayList<>()",
                "x-csharp-default": "new List<string>()",
            },
        ),
    ]
    locale: Annotated[
        SupportedLocale | None, Field(description=_LOCALE_DESCRIPTION)
    ] = None
    delivery_controls: Annotated[
        DeliveryControlParams | None,
        Field(
            description=(
                "Optional independent controls for recompute, input "
                "reference binding, continuation confirmation, or stopping "
                "pending late delivery."
            )
        ),
    ] = None


class DeepGenomeAgent(BaseModel):
    """Input parameters for comprehensive deep genome gene analysis.

    Attributes:
        species_code: Supported three-letter species code.
        gene_id: Single target gene identifier in the selected species.
        locale: Optional response locale (``en-US`` or ``zh-CN``).
    """

    species_code: Annotated[
        str,
        Field(
            description=(
                """Three-letter species_code for the target gene. Fill this
                with one supported code, not a Latin name or common name.
                Supported species_code values are the keys of this dict: {
                'ach': 'kiwi (Actinidia chinensis)',
                'aco': 'pineapple (Ananas comosus)',
                'aly': 'Arabidopsis lyrata',
                'aof': 'garden (Asparagus officinalis)',
                'ata': 'rough-spike (Aegilops tauschii)',
                'ath': 'thale (Arabidopsis thaliana)',
                'atr': 'Amborella trichopoda',
                'bdi': 'Brachypodium distachyon',
                'bna': 'oilseed (Brassica napus)',
                'bol': 'Brassica oleracea',
                'bra': 'Brassica rapa',
                'bvu': 'suger (Beta vulgaris)',
                'can': 'pepper (Capsicum annuum)',
                'cav': 'Corylus avellana',
                'cbr': 'Chara braunii',
                'ccan': 'coffee (Coffea canephora)',
                'ccl': 'citrus (Citrus clementina)',
                'cla': 'watermelon (Citrullus lanatus)',
                'cme': 'muskmelon (Cucumis melo)',
                'cqu': 'quinoa (Chenopodium quinoa)',
                'cre': 'Chlamydomonas reinhardtii',
                'csa': 'cucumber (Cucumis sativus)',
                'dca': 'carrot (Daucus carota)',
                'dex': 'white (Digitaria exilis)',
                'ecu': 'weeping (Eragrostis curvula)',
                'egr': 'Eucalyptus grandis',
                'esa': 'saltwater (Eutrema salsugineum)',
                'ghi': 'upland (Gossypium hirsutum)',
                'gma': 'soybean (Glycine max)',
                'gra': 'cotton (Gossypium raimondii)',
                'han': 'sunflower (Helianthus annuus)',
                'hvu': 'barley (Hordeum vulgare)',
                'lpe': 'Lolium perenne',
                'lsa': 'lettuce (Lactuca sativa)',
                'mac': 'banana (Musa acuminata)',
                'mes': 'cassava (Manihot esculenta)',
                'mpo': 'liverwort (Marchantia polymorpha)',
                'mtr': 'barrel (Medicago truncatula)',
                'obr': 'wild (Oryza brachyantha)',
                'oeu': 'common (Olea europaea)',
                'osa': 'rice (Oryza sativa)',
                'pha': "Hall's (Panicum hallii)",
                'ppa': 'Physcomitrium patens',
                'ppe': 'peach (Prunus persica)',
                'psa': 'garden (Pisum sativum)',
                'pso': 'opium (Papaver somniferum)',
                'ptr': 'black (Populus trichocarpa)',
                'pvu': 'common (Phaseolus vulgaris)',
                'qlo': 'Quercus lobata',
                'rch': 'rose (Rosa chinensis)',
                'sbi': 'sorghum (Sorghum bicolor)',
                'sce': 'rye (Secale cereale)',
                'sit': 'foxtail (Setaria italica)',
                'sly': 'tomato (Solanum lycopersicum)',
                'smo': 'Selaginella moellendorffii',
                'ssp': 'sugarcane (Saccharum spontaneum)',
                'stu': 'potato (Solanum tuberosum)',
                'svi': 'green (Setaria viridis)',
                'tae': 'wheat (Triticum aestivum)',
                'tca': 'cacao (Theobroma cacao)',
                'tdi': 'emmer (Triticum dicoccoides)',
                'tpr': 'red (Trifolium pratense)',
                'ttu': 'durum (Triticum turgidum)',
                'vvi': 'grape (Vitis vinifera)',
                'zma': 'maize (Zea mays)'}"""
            ),
        ),
    ]
    gene_id: Annotated[
        str,
        Field(
            description="Single target gene identifier in the selected "
            "species_code, such as a locus ID or accepted database gene "
            "ID. Do not include multiple genes, trait IDs, or free-form "
            "questions.",
        ),
    ]
    locale: Annotated[
        SupportedLocale | None, Field(description=_LOCALE_DESCRIPTION)
    ] = None


class ReviewAgent(BaseModel):
    """Input parameters for broad literature review and report generation.

    Attributes:
        user_query: Broad review topic and desired report scope.
        obs_file_list: Optional source documents to consider in the review.
        locale: Optional response locale (``en-US`` or ``zh-CN``).
    """

    user_query: Annotated[
        str,
        Field(
            description="Broad review or report topic. Include the crop or "
            "species, biological process, trait, method, scope, comparison, "
            "and desired report angle when provided by the user."
        ),
    ]
    obs_file_list: Annotated[
        list[str],
        Field(
            description="OBS paths for optional user-uploaded papers, notes, "
            "or source documents to consider during review generation. Use "
            "complete OBS paths exactly as provided, pass [] when no files "
            "are supplied, and do not invent file paths. Supported file "
            "types: PPTX, DOCX, XLSX, XLS, PDF, Outlook.",
            json_schema_extra={
                "example": [
                    "/obs/phytomni/path/to/document.pdf",
                    "/obs/phytomni/path/to/document.docx",
                ],
                "x-java-default": "new ArrayList<>()",
                "x-csharp-default": "new List<string>()",
            },
        ),
    ]
    locale: Annotated[
        SupportedLocale | None, Field(description=_LOCALE_DESCRIPTION)
    ] = None
    verification: Annotated[
        VerificationRequest | None,
        Field(
            description=(
                "Optional out-of-band C3 claim verification request "
                "(initial auto/all/selected or recheck)."
            )
        ),
    ] = None


class BriefGeneAgent(BaseModel):
    """Input parameters for a concise single-gene function report.

    Attributes:
        user_query: One plant gene or transcript identifier to summarize.
        locale: Optional response locale (``en-US`` or ``zh-CN``).
    """

    user_query: Annotated[
        str,
        Field(
            description="One plant gene ID or transcript ID to summarize. "
            "Prefer the exact identifier supplied by the user and do not use "
            "gene symbols, species names, multiple genes, or a full research "
            "question as this value.",
        ),
    ]
    locale: Annotated[
        SupportedLocale | None, Field(description=_LOCALE_DESCRIPTION)
    ] = None
    verification: Annotated[
        VerificationRequest | None,
        Field(
            description=(
                "Optional out-of-band C3 claim verification request kept "
                "separate from the single gene identifier in user_query."
            )
        ),
    ] = None


class InSilicoResearchAgent(BaseModel):
    """Input parameters for paper-driven in silico research task submission.

    Attributes:
        user_query: Paper text or study context to decompose into tasks.
        data_list: OBS dataset paths mapped to role descriptions.
        obs_file_list: Optional uploaded papers or context files.
        interop_mode: External delegation policy. Defaults to local-only.
        interop_targets: Operator-registered target ids eligible for
            delegation.
        locale: Optional response locale (``en-US`` or ``zh-CN``).
    """

    user_query: Annotated[
        str,
        Field(
            description="Scientific paper text, abstract, methods/results "
            "context, or study description to decompose into computational "
            "research objectives. If the paper is uploaded as a file, include "
            "the user's instruction or brief context here."
        ),
    ]
    data_list: Annotated[
        dict[str, str],
        Field(
            description="Dictionary of datasets available for the extracted "
            "in silico tasks. Each key must be a complete OBS path to a data "
            "file, and each value must describe the file's biological source, "
            "format, assay or sequencing type, sample condition, quality "
            "notes, and intended use in reproducibility analysis. Use {} "
            "only when no datasets are supplied.",
            json_schema_extra={
                "example": {
                    "/obs/phytomni/path/to/reference.fasta": "Reference "
                    "genome assembly for target organism.",
                    "/obs/phytomni/path/to/sequence.fastq": "Illumina WGS "
                    "data, 150bp read, for SNP/InDel detection.",
                },
                "x-java-default": "new HashMap<>()",
                "x-csharp-default": "new Dictionary<string, string>()",
            },
        ),
    ]
    obs_file_list: Annotated[
        list[str],
        Field(
            description="OBS paths for optional uploaded paper or context "
            "files used to extract research objectives. Use complete OBS "
            "paths exactly as provided, pass [] when no files are supplied, "
            "and do not invent file paths. Supported file types: PPTX, "
            "DOCX, XLSX, XLS, PDF, Outlook.",
            json_schema_extra={
                "example": [
                    "/obs/phytomni/path/to/document.pdf",
                    "/obs/phytomni/path/to/document.docx",
                ],
                "x-java-default": "new ArrayList<>()",
                "x-csharp-default": "new List<string>()",
            },
        ),
    ]
    interop_mode: Literal["off", "auto", "required"] = Field(
        default="off",
        description=(
            "External capability delegation policy: 'off' keeps execution "
            "local and never discovers or invokes a peer; 'auto' may use "
            "an eligible registered MCP/A2A target and falls back locally "
            "when it cannot obtain evidence; 'required' fails the request "
            "unless an eligible target returns external evidence."
        ),
    )
    interop_targets: list[str] = Field(
        default_factory=list,
        description=(
            "Operator-registered external target ids eligible for this "
            "request. Never provide a URL, command, credential, or token."
        ),
    )
    locale: Annotated[
        SupportedLocale | None, Field(description=_LOCALE_DESCRIPTION)
    ] = None
    delivery_controls: Annotated[
        DeliveryControlParams | None,
        Field(
            description=(
                "Optional independent controls for recompute, input "
                "reference binding, continuation confirmation, or stopping "
                "pending late delivery."
            )
        ),
    ] = None


class DigitalDesignAgent(BaseModel):
    """Input parameters for protein and promoter design task submission.

    Attributes:
        species_code: Three-letter species code for design analysis.
        gene_id: Single target gene identifier.
        interop_mode: External delegation policy. Defaults to local-only.
        interop_targets: Operator-registered target ids eligible for
            delegation.
        locale: Optional response locale (``en-US`` or ``zh-CN``).
    """

    species_code: Annotated[
        str,
        Field(
            description=(
                """Three-letter species_code for the target gene. Fill this
                with one supported code, not a Latin name or common name.
                Supported species_code values are the keys of this dict: {
                'ach': 'kiwi (Actinidia chinensis)',
                'aco': 'pineapple (Ananas comosus)',
                'aly': 'Arabidopsis lyrata',
                'aof': 'garden (Asparagus officinalis)',
                'ata': 'rough-spike (Aegilops tauschii)',
                'ath': 'thale (Arabidopsis thaliana)',
                'atr': 'Amborella trichopoda',
                'bdi': 'Brachypodium distachyon',
                'bna': 'oilseed (Brassica napus)',
                'bol': 'Brassica oleracea',
                'bra': 'Brassica rapa',
                'bvu': 'suger (Beta vulgaris)',
                'can': 'pepper (Capsicum annuum)',
                'cav': 'Corylus avellana',
                'cbr': 'Chara braunii',
                'ccan': 'coffee (Coffea canephora)',
                'ccl': 'citrus (Citrus clementina)',
                'cla': 'watermelon (Citrullus lanatus)',
                'cme': 'muskmelon (Cucumis melo)',
                'cqu': 'quinoa (Chenopodium quinoa)',
                'cre': 'Chlamydomonas reinhardtii',
                'csa': 'cucumber (Cucumis sativus)',
                'dca': 'carrot (Daucus carota)',
                'dex': 'white (Digitaria exilis)',
                'ecu': 'weeping (Eragrostis curvula)',
                'egr': 'Eucalyptus grandis',
                'esa': 'saltwater (Eutrema salsugineum)',
                'ghi': 'upland (Gossypium hirsutum)',
                'gma': 'soybean (Glycine max)',
                'gra': 'cotton (Gossypium raimondii)',
                'han': 'sunflower (Helianthus annuus)',
                'hvu': 'barley (Hordeum vulgare)',
                'lpe': 'Lolium perenne',
                'lsa': 'lettuce (Lactuca sativa)',
                'mac': 'banana (Musa acuminata)',
                'mes': 'cassava (Manihot esculenta)',
                'mpo': 'liverwort (Marchantia polymorpha)',
                'mtr': 'barrel (Medicago truncatula)',
                'obr': 'wild (Oryza brachyantha)',
                'oeu': 'common (Olea europaea)',
                'osa': 'rice (Oryza sativa)',
                'pha': "Hall's (Panicum hallii)",
                'ppa': 'Physcomitrium patens',
                'ppe': 'peach (Prunus persica)',
                'psa': 'garden (Pisum sativum)',
                'pso': 'opium (Papaver somniferum)',
                'ptr': 'black (Populus trichocarpa)',
                'pvu': 'common (Phaseolus vulgaris)',
                'qlo': 'Quercus lobata',
                'rch': 'rose (Rosa chinensis)',
                'sbi': 'sorghum (Sorghum bicolor)',
                'sce': 'rye (Secale cereale)',
                'sit': 'foxtail (Setaria italica)',
                'sly': 'tomato (Solanum lycopersicum)',
                'smo': 'Selaginella moellendorffii',
                'ssp': 'sugarcane (Saccharum spontaneum)',
                'stu': 'potato (Solanum tuberosum)',
                'svi': 'green (Setaria viridis)',
                'tae': 'wheat (Triticum aestivum)',
                'tca': 'cacao (Theobroma cacao)',
                'tdi': 'emmer (Triticum dicoccoides)',
                'tpr': 'red (Trifolium pratense)',
                'ttu': 'durum (Triticum turgidum)',
                'vvi': 'grape (Vitis vinifera)',
                'zma': 'maize (Zea mays)'}"""
            ),
        ),
    ]
    gene_id: Annotated[
        str,
        Field(
            description="Single target gene identifier for protein and "
            "promoter design in the selected species_code. Do not include "
            "multiple genes, trait IDs, or a general function-analysis "
            "question.",
        ),
    ]
    interop_mode: Literal["off", "auto", "required"] = Field(
        default="off",
        description=(
            "External capability delegation policy: 'off' keeps execution "
            "local and never discovers or invokes a peer; 'auto' may use "
            "an eligible registered MCP/A2A target and falls back locally "
            "when it cannot obtain evidence; 'required' fails the request "
            "unless an eligible target returns external evidence."
        ),
    )
    interop_targets: list[str] = Field(
        default_factory=list,
        description=(
            "Operator-registered external target ids eligible for this "
            "request. Never provide a URL, command, credential, or token."
        ),
    )
    locale: Annotated[
        SupportedLocale | None, Field(description=_LOCALE_DESCRIPTION)
    ] = None


class GeneNetworkAgent(BaseModel):
    """Input parameters for trait-associated gene network task submission.

    Attributes:
        species_code: Three-letter species code for network analysis.
        to_id: Trait Ontology identifier for the target phenotype.
        locale: Optional response locale (``en-US`` or ``zh-CN``).
    """

    species_code: Annotated[
        str,
        Field(
            description=("""Three-letter species_code for trait-associated gene
                network analysis. Fill this with one supported code, not a
                Latin name or common name. Supported species_code values
                are the keys of this dict: {
                'ach': 'kiwi (Actinidia chinensis)',
                'aco': 'pineapple (Ananas comosus)',
                'aly': 'Arabidopsis lyrata',
                'aof': 'garden (Asparagus officinalis)',
                'ata': 'rough-spike (Aegilops tauschii)',
                'ath': 'thale (Arabidopsis thaliana)',
                'atr': 'Amborella trichopoda',
                'bdi': 'Brachypodium distachyon',
                'bna': 'oilseed (Brassica napus)',
                'bol': 'Brassica oleracea',
                'bra': 'Brassica rapa',
                'bvu': 'suger (Beta vulgaris)',
                'can': 'pepper (Capsicum annuum)',
                'cav': 'Corylus avellana',
                'cbr': 'Chara braunii',
                'ccan': 'coffee (Coffea canephora)',
                'ccl': 'citrus (Citrus clementina)',
                'cla': 'watermelon (Citrullus lanatus)',
                'cme': 'muskmelon (Cucumis melo)',
                'cqu': 'quinoa (Chenopodium quinoa)',
                'cre': 'Chlamydomonas reinhardtii',
                'csa': 'cucumber (Cucumis sativus)',
                'dca': 'carrot (Daucus carota)',
                'dex': 'white (Digitaria exilis)',
                'ecu': 'weeping (Eragrostis curvula)',
                'egr': 'Eucalyptus grandis',
                'esa': 'saltwater (Eutrema salsugineum)',
                'ghi': 'upland (Gossypium hirsutum)',
                'gma': 'soybean (Glycine max)',
                'gra': 'cotton (Gossypium raimondii)',
                'han': 'sunflower (Helianthus annuus)',
                'hvu': 'barley (Hordeum vulgare)',
                'lpe': 'Lolium perenne',
                'lsa': 'lettuce (Lactuca sativa)',
                'mac': 'banana (Musa acuminata)',
                'mes': 'cassava (Manihot esculenta)',
                'mpo': 'liverwort (Marchantia polymorpha)',
                'mtr': 'barrel (Medicago truncatula)',
                'obr': 'wild (Oryza brachyantha)',
                'oeu': 'common (Olea europaea)',
                'osa': 'rice (Oryza sativa)',
                'pha': "Hall's (Panicum hallii)",
                'ppa': 'Physcomitrium patens',
                'ppe': 'peach (Prunus persica)',
                'psa': 'garden (Pisum sativum)',
                'pso': 'opium (Papaver somniferum)',
                'ptr': 'black (Populus trichocarpa)',
                'pvu': 'common (Phaseolus vulgaris)',
                'qlo': 'Quercus lobata',
                'rch': 'rose (Rosa chinensis)',
                'sbi': 'sorghum (Sorghum bicolor)',
                'sce': 'rye (Secale cereale)',
                'sit': 'foxtail (Setaria italica)',
                'sly': 'tomato (Solanum lycopersicum)',
                'smo': 'Selaginella moellendorffii',
                'ssp': 'sugarcane (Saccharum spontaneum)',
                'stu': 'potato (Solanum tuberosum)',
                'svi': 'green (Setaria viridis)',
                'tae': 'wheat (Triticum aestivum)',
                'tca': 'cacao (Theobroma cacao)',
                'tdi': 'emmer (Triticum dicoccoides)',
                'tpr': 'red (Trifolium pratense)',
                'ttu': 'durum (Triticum turgidum)',
                'vvi': 'grape (Vitis vinifera)',
                'zma': 'maize (Zea mays)'}"""),
        ),
    ]
    to_id: Annotated[
        str,
        Field(
            description="Trait Ontology identifier for the target phenotype, "
            "formatted like 'TO:0000207'. Fill this with a TO ID, not a gene "
            "ID or free-text trait name. If the user did not provide a "
            "reliable TO ID, ask for clarification instead of guessing.",
        ),
    ]
    locale: Annotated[
        SupportedLocale | None, Field(description=_LOCALE_DESCRIPTION)
    ] = None


class GetTaskStatus(BaseModel):
    """Input parameters for a non-blocking task-status lookup.

    Attributes:
        task_id: The task id returned by a prior async submission.
    """

    task_id: Annotated[
        str,
        Field(
            description="The task id returned by a prior asynchronous "
            "submission (AnalystAgent, DeepGenomeAgent, DigitalDesignAgent, "
            "GeneNetworkAgent, or InSilicoResearchAgent). This performs a "
            "single non-blocking status lookup — submit first, then poll "
            "with this tool; it never waits for completion.",
        ),
    ]


class PhytomniAgents(StrEnum):
    """Public MCP tool names and their routing descriptions.

    ``AGENT_TOOL_DEFINITIONS`` is the single list used by MCP
    ``list_tools`` and the HTTP Expert router. Environment, Evolution,
    and Expert are not MCP tools: the first two are Analyst-backed
    subgraphs, and Expert is the HTTP ``/v1/query/route`` selector.

    Members:
        CHAT_AGENT: Immediate self-contained Q&A or file summary.
        KNOWLEDGE_AGENT: Retrieval-grounded plant-science answer.
        DATA_AGENT: Exact database records, not a narrative.
        ANALYST_AGENT: Submit a bioinformatics analysis workflow.
        REVIEW_AGENT: Broad multi-study review or report.
        BRIEF_GENE_AGENT: Concise function report for one gene id.
        DEEP_GENOME_AGENT: Comprehensive single-gene pipeline.
        IN_SILICO_RESEARCH_AGENT: Reproduce a named paper's analysis.
        DIGITAL_DESIGN_AGENT: Promoter and protein design for one gene.
        GENE_NETWORK_AGENT: Trait-associated gene-network analysis.
        GET_TASK_STATUS: Non-blocking poll of a prior async submission.
    """

    CHAT_AGENT = "ChatAgent"
    CHAT_AGENT_DESCRIPTION = (
        "Choose ChatAgent for immediate self-contained assistance such as "
        "calculations, unit or time conversion, rewriting, translation, or "
        "general explanations. For these direct requests, always select "
        "ChatAgent and pass the full request as user_query. Do not use it for "
        "literature retrieval, exact database results, gene reports, broad "
        "reviews, paper replication, or computational workflows."
    )
    KNOWLEDGE_AGENT = "KnowledgeAgent"
    KNOWLEDGE_AGENT_DESCRIPTION = (
        "Use for a focused plant-science question whose answer must be "
        "grounded in retrieved literature, patents, books, or supplied "
        "documents. Return a sourced answer to the specific question; do "
        "not choose this for broad multi-section reviews, structured "
        "database results, paper-analysis reproduction, or computational "
        "task submission."
    )
    DATA_AGENT = "DataAgent"
    DATA_AGENT_DESCRIPTION = (
        "Select this agent when the desired answer is a database result "
        "rather than a narrative explanation or submitted analysis. It "
        "returns exact records, values, counts, comparisons, and tables for "
        "constrained botanical queries, including gene, genomic-region, "
        "sample, cultivar, trait, and interaction requests. Do not use it "
        "for literature retrieval, paper replication, gene reports, or "
        "workflow execution."
    )
    ANALYST_AGENT = "AnalystAgent"
    ANALYST_AGENT_DESCRIPTION = (
        "Select AnalystAgent for any request to perform or run a "
        "bioinformatics analysis. It accepts a research goal plus optional "
        "datasets; when the "
        "user says data are provided but no OBS path is present, still select "
        "this tool and use data_list={} rather than answering directly. Use "
        "it "
        "for co-expression, differential expression, enrichment, sequencing, "
        "phylogeny, variant, and peak analyses. Do not use it for paper "
        "replication, literature, database facts, gene reports, design, or "
        "trait networks."
    )
    REVIEW_AGENT = "ReviewAgent"
    REVIEW_AGENT_DESCRIPTION = (
        "Choose ReviewAgent for a broad, comprehensive, multi-study "
        "scientific review or report. This includes cross-process questions "
        "about how multiple hormones, stresses, traits, technologies, or "
        "mechanisms affect a topic and requests for comparison, synthesis, "
        "critique, or future directions. Do not use it for one focused "
        "evidence question, exact database data, a single-gene report, paper "
        "replication, or workflow execution."
    )
    BRIEF_GENE_AGENT = "BriefGeneAgent"
    BRIEF_GENE_AGENT_DESCRIPTION = (
        "Use when the user asks what one identified plant gene or "
        "transcript does and wants a concise function report combining "
        "available annotations with supporting literature. The request "
        "should contain an accepted database gene ID; do not choose this "
        "for database table queries, comprehensive computational gene "
        "analysis, sequence design, or multi-gene review."
    )
    DEEP_GENOME_AGENT = "DeepGenomeAgent"
    DEEP_GENOME_AGENT_DESCRIPTION = (
        "Use when the user requests a comprehensive computational analysis "
        "of one plant gene using species_code and gene_id, including "
        "functional context, homologs, interactions, experiments, "
        "protocols, and a detailed report. Submit the deep gene-analysis "
        "pipeline; do not choose this for a concise function summary, "
        "promoter or protein design, or general literature Q&A."
    )
    IN_SILICO_RESEARCH_AGENT = "InSilicoResearchAgent"
    IN_SILICO_RESEARCH_AGENT_DESCRIPTION = (
        "Choose InSilicoResearchAgent whenever the user asks to replicate, "
        "reproduce, or reanalyze the data analysis, methods, or results of a "
        "named article or paper. Decompose the study into executable "
        "computational research objectives and submit the paper-driven tasks, "
        "with or without supplied datasets. Do not use it for a literature "
        "summary, broad review, exact database facts, gene report, or "
        "unrelated workflow."
    )
    DIGITAL_DESIGN_AGENT = "DigitalDesignAgent"
    DIGITAL_DESIGN_AGENT_DESCRIPTION = (
        "Use when the user requests computational optimization or design "
        "of both promoter and protein sequences for one gene, identified "
        "by species_code and gene_id. Submit the dedicated design analyses; "
        "do not choose this for explaining gene function, comprehensive "
        "gene characterization, ordinary sequence analysis, or literature "
        "retrieval."
    )
    GENE_NETWORK_AGENT = "GeneNetworkAgent"
    GENE_NETWORK_AGENT_DESCRIPTION = (
        "Use when the user wants to engineer a concrete plant trait by "
        "identifying or analyzing trait-associated gene networks for a "
        "species, with species_code and an active Trait Ontology to_id. "
        "Submit the trait-network analysis; do not choose this for general "
        "hormone explanations, free-form interaction questions, literature "
        "reviews, or single-gene function reports."
    )
    GET_TASK_STATUS = "GetTaskStatus"
    GET_TASK_STATUS_DESCRIPTION = (
        "Use to check a previously submitted task's status without "
        "blocking. Pass the task_id returned by an async submission "
        "(Analyst/DeepGenome/DigitalDesign/GeneNetwork/InSilicoResearch); "
        "it returns the recorded status and output_dir merged with one "
        "live platform status check. Submit first, then poll with this."
    )


# (tool name, routing description, request model) for every dispatchable
# agent, in the same order the MCP ``list_tools`` surface emits them. The
# MCP ``list_tools`` handler and the in-process expert router both derive
# their tool lists from this single tuple so the two surfaces stay
# byte-equivalent and a new agent cannot be exposed on one but not the
# other.
AGENT_TOOL_DEFINITIONS: tuple[
    tuple[PhytomniAgents, PhytomniAgents, type[BaseModel]], ...
] = tuple(
    (
        getattr(PhytomniAgents, item.enum_key),
        getattr(PhytomniAgents, f"{item.enum_key}_DESCRIPTION"),
        globals()[item.schema],
    )
    for item in PUBLIC_AGENT_CATALOG
)


def public_tool_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Build a public JSON schema verified free of transport-private keys."""
    schema = model.model_json_schema()
    leaked = verify_mcp_schema_clean(schema)
    if leaked:
        raise GenomeDeliveryContractError("forbidden_private_field", leaked[0])
    return schema


def sanitize_mcp_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip transport-private fields before emitting an MCP response."""
    return strip_transport_private_fields(payload)


def agent_openai_tool_specs() -> list[dict[str, Any]]:
    """Return the dispatchable agents as OpenAI function-tool dicts.

    Builds one ``{"type": "function", "function": {...}}`` entry per
    agent in ``AGENT_TOOL_DEFINITIONS`` (GetTaskStatus excluded), shaped
    to match ``mcp_client_phytomni.client.PhytomniMcpClient.openai_tools``
    so an in-process router selects tools identically to the stdio client.

    Returns:
        OpenAI Chat Completions ``tools`` list for autonomous routing.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": name.value,
                "description": description.value,
                "parameters": public_tool_schema(model),
            },
        }
        for name, description, model in AGENT_TOOL_DEFINITIONS
    ]
