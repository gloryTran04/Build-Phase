import { describe, expect, it } from "vitest";
import { interpolate, reasonText, smartFixLabel, VI, type TFn } from "./i18n";

const identity: TFn = (key, vars) => interpolate(key, vars);

describe("interpolate", () => {
  it("fills known placeholders and leaves unknown ones untouched", () => {
    expect(interpolate("Box #{id} of {cls} near {where}", { id: 3, cls: "car" })).toBe("Box #3 of car near {where}");
  });
});

describe("reasonText", () => {
  const reason = {
    issue_type: "DUPLICATE_BOX",
    message_vi: "Box trùng",
    message_en: "Duplicate box",
    annotation_id: 7,
    target_class: "car",
  };

  it("uses the backend message for the selected language", () => {
    expect(reasonText("vi", reason)).toBe("Box trùng");
    expect(reasonText("en", reason)).toBe("Duplicate box");
  });

  it("builds an English sentence when the backend only sent Vietnamese", () => {
    const text = reasonText("en", { ...reason, message_en: undefined, issue_type: "TINY_OR_INVALID_BOX" });
    expect(text).toContain("#7");
    expect(text).toContain("car");
  });
});

describe("smartFixLabel", () => {
  it("labels a restore differently from a plain missing box", () => {
    const sf = { action: "add_box" as const, label: "", target_class: "pedestrian", annotation_id: null, suggested_bbox: null };
    expect(smartFixLabel(identity, "ACCIDENTAL_DELETION", sf)).toContain("Restore");
    expect(smartFixLabel(identity, "MISSING_OBJECT", sf)).toContain("missing");
  });
});

describe("Vietnamese dictionary", () => {
  it("has no empty translations", () => {
    const empty = Object.entries(VI).filter(([, v]) => !v.trim());
    expect(empty).toEqual([]);
  });

  it("keeps every placeholder of the English key", () => {
    const broken = Object.entries(VI).filter(([en, vi]) => {
      const need = en.match(/\{\w+\}/g) ?? [];
      return need.some((ph) => !vi.includes(ph));
    });
    expect(broken.map(([en]) => en)).toEqual([]);
  });
});
