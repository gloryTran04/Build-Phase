import { useMemo, useState } from "react";
import {
  createColumnHelper,
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  type SortingState,
  useReactTable,
} from "@tanstack/react-table";
import { ArrowUpDown, ChevronLeft, ChevronRight, Edit3, Scan } from "lucide-react";
import type { FrameListItem, PaginatedFramesResponse } from "../types/qc";
import { TierBadge, ZincButton } from "../components/ui/Primitives";

const colHelper = createColumnHelper<FrameListItem>();

export function QueueDataTablePage({
  framesPage,
  onPageChange,
  onOpenInEditor,
}: {
  framesPage: PaginatedFramesResponse | null;
  onPageChange: (page: number) => void;
  onOpenInEditor: (imageId: string) => void;
}) {
  const [sorting, setSorting] = useState<SortingState>([]);

  const columns = useMemo(
    () => [
      colHelper.accessor("rank", {
        header: "Rank",
        cell: (info) => (
          <span className="font-mono font-semibold tabular-nums">#{info.getValue()}</span>
        ),
      }),
      colHelper.accessor("image_id", {
        header: "Image ID",
        cell: (info) => (
          <div className="flex items-center gap-1.5">
            <span className="font-mono text-xs">{info.getValue()}</span>
            {info.row.original.is_edited && (
              <span className="inline-flex items-center gap-0.5 px-1.5 py-0.2 rounded bg-muted text-[10px] font-mono">
                <Edit3 className="w-2.5 h-2.5" /> edited
              </span>
            )}
          </div>
        ),
      }),
      colHelper.accessor("cvat_frame", {
        header: "CVAT",
        cell: (info) => <span className="font-mono tabular-nums">F#{info.getValue()}</span>,
      }),
      colHelper.accessor("annotator_id", {
        header: "Annotator",
        cell: (info) => (
          <span className="px-2 py-0.5 rounded border border-border bg-muted/40 font-mono text-xs">
            {info.getValue()}
          </span>
        ),
      }),
      colHelper.accessor("domain", {
        header: "Domain / Weather",
        cell: (info) => (
          <span className="text-xs text-muted-foreground">
            {info.getValue()} ({info.row.original.weather})
          </span>
        ),
      }),
      colHelper.accessor("box_count", {
        header: "Boxes",
        cell: (info) => <span className="font-mono tabular-nums">{info.getValue()}</span>,
      }),
      colHelper.accessor("issue_types", {
        header: "Triggered Detectors (12-Engine)",
        enableSorting: false,
        cell: (info) => {
          const codes = info.getValue();
          if (codes.length === 0) {
            return <span className="text-xs text-muted-foreground font-mono">CLEAN</span>;
          }
          return (
            <div className="flex flex-wrap gap-1">
              {codes.map((c) => (
                <span
                  key={c}
                  className="px-1.5 py-0.5 rounded border border-border bg-muted/50 font-mono text-[11px]"
                >
                  {c}
                </span>
              ))}
            </div>
          );
        },
      }),
      colHelper.accessor("risk_score", {
        header: "Risk Score",
        cell: (info) => (
          <TierBadge
            tier={info.row.original.priority_tier}
            score={info.getValue()}
            isCleanOverride={info.row.original.issue_count === 0}
          />
        ),
      }),
      colHelper.display({
        id: "actions",
        header: "",
        cell: (info) => (
          <div className="text-right">
            <ZincButton
              size="xs"
              variant="outline"
              onClick={(e) => {
                e.stopPropagation();
                onOpenInEditor(info.row.original.image_id);
              }}
            >
              <Scan className="w-3.5 h-3.5" strokeWidth={1.75} />
              <span>Inspect &amp; Edit</span>
            </ZincButton>
          </div>
        ),
      }),
    ],
    [onOpenInEditor]
  );

  const data = framesPage?.items ?? [];
  const table = useReactTable({
    data,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  });

  const totalPages = framesPage
    ? Math.max(1, Math.ceil(framesPage.total_filtered / framesPage.page_size))
    : 1;

  return (
    <div className="rounded-lg border border-border bg-card overflow-hidden">
      <div className="px-4 py-3 border-b border-border bg-muted/30 flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="font-semibold text-[13px]">
            Dataset Triage Queue Data Table (@tanstack/react-table)
          </div>
          <div className="text-xs text-muted-foreground">
            Showing {framesPage?.total_filtered ?? 0} filtered frames inside active{" "}
            {framesPage?.effective_budget_pct ?? 20}% review slice ({framesPage?.total_in_slice ?? 0} slice frames).
          </div>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse text-xs">
          <thead>
            {table.getHeaderGroups().map((hg) => (
              <tr key={hg.id} className="border-b border-border bg-muted/20 text-muted-foreground">
                {hg.headers.map((header) => (
                  <th key={header.id} className="py-2.5 px-3 font-medium whitespace-nowrap">
                    {header.isPlaceholder ? null : (
                      <button
                        type="button"
                        onClick={header.column.getToggleSortingHandler()}
                        className={`inline-flex items-center gap-1 ${
                          header.column.getCanSort() ? "cursor-pointer hover:text-foreground" : ""
                        }`}
                      >
                        {flexRender(header.column.columnDef.header, header.getContext())}
                        {header.column.getCanSort() && (
                          <ArrowUpDown className="w-3 h-3 opacity-60" />
                        )}
                      </button>
                    )}
                  </th>
                ))}
              </tr>
            ))}
          </thead>
          <tbody className="divide-y divide-border">
            {table.getRowModel().rows.length === 0 ? (
              <tr>
                <td colSpan={columns.length} className="py-10 text-center text-muted-foreground">
                  No frames match the active faceted filters.
                </td>
              </tr>
            ) : (
              table.getRowModel().rows.map((row) => (
                <tr
                  key={row.id}
                  onClick={() => onOpenInEditor(row.original.image_id)}
                  className="hover:bg-accent/50 cursor-pointer transition-colors"
                >
                  {row.getVisibleCells().map((cell) => (
                    <td key={cell.id} className="py-2.5 px-3">
                      {flexRender(cell.column.columnDef.cell, cell.getContext())}
                    </td>
                  ))}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {framesPage && (
        <div className="px-4 py-2.5 border-t border-border bg-muted/20 flex items-center justify-between text-xs">
          <span className="text-muted-foreground font-mono tabular-nums">
            Page {framesPage.page} of {totalPages} ({framesPage.total_filtered} rows)
          </span>
          <div className="flex items-center gap-1.5">
            <ZincButton
              size="xs"
              disabled={framesPage.page <= 1}
              onClick={() => onPageChange(framesPage.page - 1)}
            >
              <ChevronLeft className="w-3.5 h-3.5" />
              <span>Previous</span>
            </ZincButton>
            <ZincButton
              size="xs"
              disabled={framesPage.page >= totalPages}
              onClick={() => onPageChange(framesPage.page + 1)}
            >
              <span>Next</span>
              <ChevronRight className="w-3.5 h-3.5" />
            </ZincButton>
          </div>
        </div>
      )}
    </div>
  );
}
