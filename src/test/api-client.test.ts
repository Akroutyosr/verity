import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ask,
  getMeta,
  isMockMode,
  PARSE_ERROR_MESSAGE,
  resume,
  selectMockResponse,
} from "@/lib/api";

describe("Verity API client", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  it("serves mock responses when VITE_API_URL is unset", async () => {
    vi.stubEnv("VITE_API_URL", "");
    expect(isMockMode()).toBe(true);

    const meta = await getMeta();
    expect(meta.dataset).toBe("bikeshare");

    const single = await ask("How many trips?");
    expect(single.status).toBe("answer");

    const dashboard = await ask("Why did net revenue drop in Dubai?");
    expect(dashboard.status).toBe("dashboard");

    const resumed = await resume("thread-123", "2025");
    expect(resumed.status).toBe("answer");
    if (resumed.status === "answer") {
      expect(resumed.thread_id).toBe("thread-123");
    }
  });

  it("keyword-routes mock mode to each status shape", () => {
    expect((selectMockResponse("Delete all emails") as { status: string }).status).toBe("refused");
    expect((selectMockResponse("Trigger a timeout error") as { status: string }).status).toBe(
      "error",
    );
    expect((selectMockResponse("Show bike usage") as { status: string }).status).toBe(
      "needs_input",
    );
    expect((selectMockResponse("Trips in 2030") as { status: string }).status).toBe("answer");
    expect((selectMockResponse("Compare trips by month") as { status: string }).status).toBe(
      "answer",
    );
  });

  it("sends thread_id on resume()", async () => {
    vi.stubEnv("VITE_API_URL", "http://localhost:8000");
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          contract_version: "1",
          notes: [],
          status: "answer",
          answer: "Done",
          columns: [],
          rows: [],
          display_rows: [],
          thread_id: "abc-123",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const res = await resume("abc-123", "2025");
    expect(res.status).toBe("answer");
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    const [url, init] = fetchSpy.mock.calls[0]!;
    expect(url).toBe("http://localhost:8000/resume");
    expect(JSON.parse(String(init?.body))).toEqual({ thread_id: "abc-123", answer: "2025" });
  });

  it("returns parse error card when response does not match schema", async () => {
    vi.stubEnv("VITE_API_URL", "http://localhost:8000");
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ status: "unknown_shape", broken: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    const res = await ask("Anything");
    expect(res.status).toBe("error");
    if (res.status === "error") {
      expect(res.message).toBe(PARSE_ERROR_MESSAGE);
    }
  });

  it("cancels requests when AbortController aborts", async () => {
    vi.stubEnv("VITE_API_URL", "http://localhost:8000");
    const controller = new AbortController();
    vi.spyOn(globalThis, "fetch").mockImplementation((_url, init) => {
      return new Promise((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => {
          const err = new Error("aborted");
          err.name = "AbortError";
          reject(err);
        });
      });
    });

    const promise = ask("Slow query", null, controller.signal);
    controller.abort();
    await expect(promise).rejects.toThrow();
  });
});
