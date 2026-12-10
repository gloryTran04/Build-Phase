import { useEffect, useState } from "react";
import { GitCompare, Scan } from "lucide-react";
import { qcApi } from "../api/client";
import type { PrelabelDiffRow } from "../types/qc";
import { TierBadge, ZincButton } from "../components/ui/Primitives";

export function PrelabelDiffPage({
  datasetId,
  onOpenInEditor,
}: {
  datasetId: string;
  onOpenInEditor: (imageId: string) => void;
}) {
  const [items, setItems] = useState<PrelabelDiffRow[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    qcApi
      .getPrelabelDiff()
      .then((res) => setItems(res.items))
      .finally(() => setLoading(false));
  }, [datasetId]);

  return (
    <div className="rounded-lg border border-border bg-card overflow-hidden">
      <div className="px-4 py-3 border-b border-border bg-muted/30 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <GitCompare className="w-4 h-4 text-muted-foreground" strokeWidth={1.75} />
          <div>
            <div className="font-semibold text-[13px]">
              Pre-Label vs Submitted Human Diff Audit
            </div>
            <div className="text-xs text-muted-foreground">
              Pinpoints accidental box deletions (ACCIDENTAL_DELETION), suspect class overrides, and zero-edit rubber-stamp submissions.
            </div>
          </div>
        </div>
        <span className="px-2 py-0.5 rounded border border-border bg-background font-mono text-xs tabular-nums">
          {items.length} flagged frames
        </span>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse text-xs">
          <thead>
            <tr className="border-b border-border bg-muted/20 text-muted-foreground">
              <th className="py-2.5 px-3 font-medium">Rank</th>
              <th className="py-2.5 px-3 font-medium">Image ID / CVAT</th>
              <th className="py-2.5 px-3 font-medium">Annotator</th>
              <th className="py-2.5 px-3 font-medium">Pre-Label &rarr; Submitted</th>
              <th className="py-2.5 px-3 font-medium">Diff Findings</th>
              <th className="py-2.5 px-3 font-medium">Risk</th>
              <th className="py-2.5 px-3 font-medium text-right">Action</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-border">
            {loading ? (
              <tr>
                <td colSpan={7} className="py-10 text-center text-muted-foreground">
                  Scanning Pre-Label vs Human Diff across dataset...
                </td>
              </tr>
            ) : items.length === 0 ? (
              <tr>
                <td colSpan={7} className="py-10 text-center text-muted-foreground">
                  Zero Pre-Label deletion or rubber-stamp conflicts remaining.
                </td>
              </tr>
            ) : (
              items.map((row) => (
                <tr
                  key={row.image_id}
                  onClick={() => onOpenInEditor(row.image_id)}
                  className="hover:bg-accent/50 cursor-pointer"
                >
                  <td className="py-2.5 px-3 font-mono font-semibold tabular-nums">#{row.rank}</td>
                  <td className="py-2.5 px-3 font-mono">
                    {row.image_id} <span className="text-muted-foreground">(F#{row.cvat_frame})</span>
                  </td>
                  <td className="py-2.5 px-3 font-mono">{row.annotator_id}</td>
                  <td className="py-2.5 px-3 font-mono tabular-nums">
                    {row.prelabel_box_count} &rarr; {row.submitted_box_count} boxes
                  </td>
                  <td className="py-2.5 px-3 space-y-1">
                    {row.issues.slice(0, 2).map((iss, idx) => (
                      <div key={idx} className="text-xs text-muted-foreground">
                        <span className="font-mono font-semibold text-foreground mr-1.5">
                          [{iss.issue_type}]
                        </span>
                        {iss.message_vi}
                      </div>
                    ))}
                  </td>
                  <td className="py-2.5 px-3">
                    <TierBadge tier={row.priority_tier} score={row.risk_score} />
                  </td>
                  <td className="py-2.5 px-3 text-right">
                    <ZincButton
                      size="xs"
                      onClick={(e) => {
                        e.stopPropagation();
                        onOpenInEditor(row.image_id);
                      }}
                    >
                      <Scan className="w-3.5 h-3.5" />
                      <span>Restore in Editor</span>
                    </ZincButton>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
