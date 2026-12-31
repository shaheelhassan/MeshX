"use client";

import { useEffect, useRef, useState } from "react";
import { Icon } from "./Icon";

export interface SelectOption {
  value: string;
  label: string;
}

interface SelectProps {
  value: string;
  options: SelectOption[];
  onChange: (value: string) => void;
  placeholder?: string;
  className?: string;
  compact?: boolean;
  align?: "left" | "right";
}

export function Select({
  value,
  options,
  onChange,
  placeholder = "Select",
  className = "",
  compact = false,
  align = "right",
}: SelectProps) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  const selected = options.find((o) => o.value === value);

  return (
    <div ref={rootRef} className={`relative inline-block ${className}`}>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="listbox"
        aria-expanded={open}
        className={`w-full flex items-center justify-between gap-1.5 rounded-lg bg-white text-black font-medium transition-colors hover:bg-zinc-100 cursor-pointer outline-none ${
          compact ? "px-2 py-1 text-[11px]" : "px-2.5 py-1.5 text-xs"
        }`}
      >
        <span className="truncate">{selected?.label ?? placeholder}</span>
        <Icon
          name="expand_more"
          size={compact ? 14 : 16}
          className={`shrink-0 text-zinc-500 transition-transform duration-150 ${
            open ? "rotate-180" : ""
          }`}
        />
      </button>

      <div
        role="listbox"
        className={`absolute z-40 mt-1.5 min-w-full w-max max-w-[220px] max-h-56 overflow-y-auto rounded-xl bg-white p-1 shadow-[0_8px_28px_rgba(0,0,0,0.12)] transition-all duration-150 ${
          align === "left" ? "left-0 origin-top-left" : "right-0 origin-top-right"
        } ${
          open
            ? "opacity-100 scale-100 translate-y-0 pointer-events-auto"
            : "opacity-0 scale-95 -translate-y-1 pointer-events-none"
        }`}
      >
        {options.length === 0 ? (
          <div className="px-2.5 py-1.5 text-[11px] text-zinc-400">{placeholder}</div>
        ) : (
          options.map((opt) => {
            const isSelected = opt.value === value;
            return (
              <button
                key={opt.value}
                type="button"
                role="option"
                aria-selected={isSelected}
                onClick={() => {
                  onChange(opt.value);
                  setOpen(false);
                }}
                className={`w-full flex items-center justify-between gap-3 rounded-lg px-2.5 py-1.5 text-left transition-colors cursor-pointer ${
                  compact ? "text-[11px]" : "text-xs"
                } ${
                  isSelected
                    ? "bg-black text-white font-medium"
                    : "text-zinc-700 hover:bg-zinc-100 hover:text-black"
                }`}
              >
                <span className="truncate">{opt.label}</span>
                {isSelected && <Icon name="check" size={14} className="shrink-0" />}
              </button>
            );
          })
        )}
      </div>
    </div>
  );
}
