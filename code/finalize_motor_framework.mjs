import path from "node:path";
import { pathToFileURL } from "node:url";

const [workspaceDir, candidatePath, finalPath, pythonExecutable] = process.argv.slice(2);
const skill = process.env.MOTOR_PPT_SKILL;
const tools = path.join(skill, "container_tools");
const { finalizePresentation } = await import(pathToFileURL(
  path.join(tools, "artifact_tool_utils.mjs"),
).href);

await finalizePresentation({
  workspaceDir,
  candidatePath,
  finalPath,
  pythonExecutable,
  requestedSlideCount: 1,
  integrityValidatorPath: path.join(tools, "inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(tools, "inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", "17145000,9144000", "--validate-bullet-geometry"],
  fontPolicy: { basis: "design", families: ["Microsoft YaHei"] },
  verifyArtifactToolImport: true,
  receiptPath: path.join(path.dirname(candidatePath), "final-validation.json"),
});

