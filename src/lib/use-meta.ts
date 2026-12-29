import { useQuery } from "@tanstack/react-query";
import { getMeta } from "./api";
import type { MetaResponse } from "./api-schema";

export function useMeta() {
  return useQuery<MetaResponse>({
    queryKey: ["verity-meta"],
    queryFn: ({ signal }) => getMeta(signal),
    staleTime: 5 * 60_000,
    retry: 1,
  });
}
