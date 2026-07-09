"""YASA sampling orchestrator.

This script automates the configuration sampling process. It converts a Universal
Variability Language (UVL) feature model into a FeatureIDE XML format. It then
executes the external Java-based YASA sampler to generate t-wise configurations.
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from flamapy.metamodels.fm_metamodel.transformations import UVLReader, FeatureIDEWriter

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("yasa_sampler")


def check_java_installed() -> None:
    """Ensures Java is installed and available in the system PATH."""
    try:
        subprocess.run(["java", "-version"], check=True, capture_output=True)
    except FileNotFoundError:
        logger.error("Java is not installed or not in the system PATH.")
        logger.error("Please install Java to run the YASA sampler.")
        sys.exit(1)


def convert_uvl_to_xml(uvl_path: Path, xml_path: Path | None = None) -> Path:
    """Converts a UVL feature model to FeatureIDE XML format.

    The YASA sampler specifically requires FeatureIDE XML as input. We use
    Flamapy to parse the UVL and write the XML translation.

    Args:
        uvl_path: Path to the input UVL feature model.
        xml_path: Optional path for the output XML. If omitted, the XML is
            saved next to the original UVL file.

    Returns:
        The file path to the generated XML.

    Raises:
        SystemExit: If the input UVL file is missing or the translation fails.
    """
    if not uvl_path.exists():
        logger.error(f"Input UVL model not found at {uvl_path}")
        sys.exit(1)

    if xml_path is None:
        xml_path = uvl_path.with_suffix('.xml')
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Converting {uvl_path.name} to XML...")

    try:
        parsed_feature_model = UVLReader(str(uvl_path)).transform()
        FeatureIDEWriter(str(xml_path), parsed_feature_model).transform()
        logger.info("UVL to XML conversion successful.")
        return xml_path
    except Exception as conversion_exception:
        logger.error(f"Failed to convert UVL to XML: {conversion_exception}")
        sys.exit(1)


def run_yasa_sampler(input_xml: Path, yasa_sampler_jar_path: Path, output_file: Path, t_wise_interaction_strength: int = 2, seed: int = 42) -> None:
    """Executes the YASA sampling JAR via a subprocess.

    Args:
        input_xml: Path to the parsed FeatureIDE XML model.
        yasa_sampler_jar_path: Path to the compiled YASA sampler JAR.
        output_file: Destination path for the sampled CSV configurations.
        t_wise_interaction_strength: The 't' in t-wise combinatorial sampling.
        seed: Random seed to ensure deterministic sampling across runs.

    Raises:
        SystemExit: If the JAR or XML is missing, or if the Java process fails.
    """
    if not yasa_sampler_jar_path.exists():
        logger.error(f"YASA JAR not found at {yasa_sampler_jar_path}")
        sys.exit(1)

    if not input_xml.exists():
        logger.error(f"Input XML model not found at {input_xml}")
        sys.exit(1)

    java_command = [
        "java", "-jar", str(yasa_sampler_jar_path), "yasa",
        "--input", str(input_xml),
        "--output", str(output_file),
        "--t", str(t_wise_interaction_strength),
        "--output-format", "SimpleCSV",
        "--completion", "random",
        "--seed", str(seed)
    ]

    logger.info(f"Running YASA sampling with t={t_wise_interaction_strength}...")
    logger.info(f"Command: {' '.join(java_command)}")

    try:
        subprocess.run(java_command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        logger.info("Sampling completed successfully!")
        logger.info(f"Output saved to: {output_file}")
    except subprocess.CalledProcessError as e:
        logger.error("YASA sampling failed!")
        logger.error(f"Standard Error:\n{e.stderr}")
        sys.exit(1)


if __name__ == "__main__":
    check_java_installed()

    parser = argparse.ArgumentParser(description="Convert UVL and run YASA sampler.")
    parser.add_argument("--uvl", type=Path, required=True, help="Path to input UVL feature model")
    parser.add_argument("--jar", type=Path, required=True, help="Path to yasa-sampler.jar")
    parser.add_argument("--out", type=Path, required=True, help="Path to output CSV")
    parser.add_argument("--xml-out", type=Path, default=None, help="Path for the generated FeatureIDE XML (defaults to alongside the UVL)")
    parser.add_argument("-t", "--t_wise_interaction_strength", type=int, default=2, help="T-wise interaction strength")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")

    args = parser.parse_args()

    xml_file_path = convert_uvl_to_xml(args.uvl, args.xml_out)

    run_yasa_sampler(
        input_xml=xml_file_path,
        yasa_sampler_jar_path=args.jar,
        output_file=args.out,
        t_wise_interaction_strength=args.t_wise_interaction_strength,
        seed=args.seed
    )