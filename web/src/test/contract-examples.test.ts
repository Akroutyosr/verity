import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { apiResponseSchema, metaResponseSchema } from "@/lib/api-schema";

const examplesDir = path.resolve(__dirname, "../../../docs/api_examples");

function responseStatus(payload: Record<string, unknown>, filename: string): string {
  if (typeof payload["status"] === "string") return payload["status"];
  if (filename.startsWith("meta_") || typeof payload["dataset"] === "string") return "meta";
  throw new Error(`${filename}: no status field and not a meta response`);
}

describe("root API contract examples", () => {
  it("parses every JSON file with the Zod schema for its status", () => {
    const filenames = fs
      .readdirSync(examplesDir)
      .filter((name) => name.endsWith(".json"))
      .sort();
    expect(filenames.length).toBeGreaterThan(0);

    for (const filename of filenames) {
      const payload = JSON.parse(
        fs.readFileSync(path.join(examplesDir, filename), "utf8"),
      ) as Record<string, unknown>;
      const status = responseStatus(payload, filename);
      const schema =
        status === "meta"
          ? metaResponseSchema
          : status === "answer" ||
              status === "needs_input" ||
              status === "refused" ||
              status === "error" ||
              status === "dashboard"
            ? apiResponseSchema
            : null;

      if (!schema) throw new Error(`${filename}: status "${status}" has no Zod schema`);
      const result = schema.safeParse(payload);
      if (!result.success) {
        throw new Error(`${filename}: ${JSON.stringify(result.error.issues, null, 2)}`);
      }
    }
  });

  it("has at least one example for every required status", () => {
    const statuses = new Set<string>();
    for (const filename of fs.readdirSync(examplesDir).filter((name) => name.endsWith(".json"))) {
      const payload = JSON.parse(
        fs.readFileSync(path.join(examplesDir, filename), "utf8"),
      ) as Record<string, unknown>;
      statuses.add(responseStatus(payload, filename));
    }

    for (const required of ["answer", "needs_input", "refused", "error", "dashboard", "meta"]) {
      expect(statuses.has(required), `missing example for status ${required}`).toBe(true);
    }
  });
});
