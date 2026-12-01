/**
 * Unit and accessibility tests for FilterPanel (with its ManualTopicForm).
 *
 * Validates: Requirements 11.2, 11.3, 17.3 (and 7.3, 7.4, 11.4-11.9 behaviour of the panel)
 */
import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { useState } from "react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";

import {
  COMPLETED_ONLY_NOTE,
  DROPPED_FILTERS_NOTICE,
  EMPTY_REGISTRY_MESSAGE,
  FilterPanel,
} from "../../src/components/FilterPanel/FilterPanel";
import { DUPLICATE_TOPIC_MESSAGE } from "../../src/components/ManualTopicForm/ManualTopicForm";
import { DATE_ORDER_MESSAGE, MAX_TOPICS_MESSAGE, type FilterSelection } from "../../src/logic/filters/filterCodec";
import { emptyRegistry, upsertFromResponse, type TopicRegistryState } from "../../src/stores/topicRegistry";

const ID_A = "11111111-1111-4111-8111-111111111111";
const ID_B = "22222222-2222-4222-8222-222222222222";
const ID_C = "33333333-3333-4333-8333-333333333333";

function uuid(n: number): string {
  return `00000000-0000-4000-8000-${String(n).padStart(12, "0")}`;
}

function registryOf(...topics: Array<[string, string]>): TopicRegistryState {
  return topics.reduce((state, [id, name]) => upsertFromResponse(state, id, name), emptyRegistry());
}

function LocationProbe() {
  const location = useLocation();
  return <output data-testid="location">{location.search}</output>;
}

interface HarnessProps {
  registry?: TopicRegistryState;
  address?: string;
  hideTopicSelection?: boolean;
  onApply?: (selection: FilterSelection) => void;
  onClear?: () => void;
}

function Panel({ registry: initial, hideTopicSelection, onApply, onClear }: Omit<HarnessProps, "address">) {
  const [registry, setRegistry] = useState<TopicRegistryState>(initial ?? emptyRegistry());
  return (
    <FilterPanel
      registry={registry}
      onRegistryChange={setRegistry}
      onApply={onApply ?? (() => undefined)}
      onClear={onClear ?? (() => undefined)}
      hideTopicSelection={hideTopicSelection}
    />
  );
}

function renderPanel(props: HarnessProps = {}) {
  const { address = "/gaps", ...rest } = props;
  return render(
    <MemoryRouter initialEntries={[address]}>
      <main>
        <h1>Filters test</h1>
        <Panel {...rest} />
        <LocationProbe />
      </main>
    </MemoryRouter>,
  );
}

function search(): string {
  return screen.getByTestId("location").textContent ?? "";
}

describe("FilterPanel: topic list", () => {
  it("shows the empty-registry message when there are no topics", () => {
    renderPanel();
    expect(screen.getByTestId("filter-empty-registry")).toHaveTextContent(EMPTY_REGISTRY_MESSAGE);
  });

  it("lists registry topics sorted case-insensitively by name", () => {
    renderPanel({ registry: registryOf([ID_A, "zebra"], [ID_B, "Apple"], [ID_C, "mango"]) });
    const labels = within(screen.getByTestId("filter-topics"))
      .getAllByRole("checkbox")
      .map((box) => (box as HTMLInputElement).labels?.[0]?.textContent);
    expect(labels).toEqual(["Apple", "mango", "zebra"]);
  });

  it("hides the topic selection when hideTopicSelection is set but keeps dates", () => {
    renderPanel({ registry: registryOf([ID_A, "Algebra"]), hideTopicSelection: true });
    expect(screen.queryByTestId("filter-topics")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Start date")).toBeInTheDocument();
    expect(screen.getByLabelText("End date")).toBeInTheDocument();
  });

  it("initializes controls from the address and labels unknown selected ids by id", () => {
    renderPanel({
      registry: registryOf([ID_A, "Algebra"]),
      address: `/gaps?topic_ids=${ID_A},${ID_B}&since=2024-01-01&until=2024-02-01&completed_only=true`,
    });
    expect(screen.getByLabelText("Algebra")).toBeChecked();
    expect(screen.getByLabelText(ID_B)).toBeChecked();
    expect(screen.getByLabelText("Start date")).toHaveValue("2024-01-01");
    expect(screen.getByLabelText("End date")).toHaveValue("2024-02-01");
    expect(screen.getByLabelText("Completed attempts only")).toBeChecked();
  });

  it("shows a notice when invalid address filters were dropped", () => {
    renderPanel({ address: "/gaps?since=not-a-date" });
    expect(screen.getByTestId("filter-dropped-notice")).toHaveTextContent(DROPPED_FILTERS_NOTICE);
  });

  it("shows no notice for a clean address", () => {
    renderPanel({ address: "/gaps?since=2024-01-01" });
    expect(screen.queryByTestId("filter-dropped-notice")).not.toBeInTheDocument();
  });
});

describe("FilterPanel: 50-topic cap (Req 11.2)", () => {
  it("blocks the 51st topic with a message and leaves the selection unchanged", async () => {
    const user = userEvent.setup();
    const ids = Array.from({ length: 51 }, (_, i) => uuid(i + 1));
    const registry = registryOf(...ids.map((id, i): [string, string] => [id, `Topic ${String(i + 1).padStart(2, "0")}`]));
    renderPanel({ registry, address: `/gaps?topic_ids=${ids.slice(0, 50).join(",")}` });

    const boxes = within(screen.getByTestId("filter-topics")).getAllByRole("checkbox");
    expect(boxes.filter((box) => (box as HTMLInputElement).checked)).toHaveLength(50);
    const fiftyFirst = screen.getByLabelText("Topic 51");
    expect(fiftyFirst).not.toBeChecked();

    await user.click(fiftyFirst);

    expect(screen.getByTestId("filter-cap-message")).toHaveTextContent(MAX_TOPICS_MESSAGE);
    expect(screen.getByLabelText("Topic 51")).not.toBeChecked();
    expect(
      within(screen.getByTestId("filter-topics"))
        .getAllByRole("checkbox")
        .filter((box) => (box as HTMLInputElement).checked),
    ).toHaveLength(50);
  });

  it("allows another selection after one topic is unchecked and clears the message", async () => {
    const user = userEvent.setup();
    const ids = Array.from({ length: 51 }, (_, i) => uuid(i + 1));
    const registry = registryOf(...ids.map((id, i): [string, string] => [id, `Topic ${String(i + 1).padStart(2, "0")}`]));
    renderPanel({ registry, address: `/gaps?topic_ids=${ids.slice(0, 50).join(",")}` });

    await user.click(screen.getByLabelText("Topic 51"));
    expect(screen.getByTestId("filter-cap-message")).toBeInTheDocument();

    await user.click(screen.getByLabelText("Topic 01"));
    expect(screen.queryByTestId("filter-cap-message")).not.toBeInTheDocument();

    await user.click(screen.getByLabelText("Topic 51"));
    expect(screen.getByLabelText("Topic 51")).toBeChecked();
  });
});

describe("FilterPanel: date order (Req 11.3)", () => {
  it("shows a field error on the end date and disables Apply when start is after end", () => {
    renderPanel();
    fireEvent.change(screen.getByLabelText("Start date"), { target: { value: "2024-05-10" } });
    fireEvent.change(screen.getByLabelText("End date"), { target: { value: "2024-05-01" } });

    const end = screen.getByLabelText("End date");
    expect(screen.getByText(DATE_ORDER_MESSAGE)).toBeInTheDocument();
    expect(end).toHaveAttribute("aria-invalid", "true");
    expect(end.getAttribute("aria-describedby")).toContain(screen.getByText(DATE_ORDER_MESSAGE).id);
    expect(screen.getByRole("button", { name: "Apply filters" })).toBeDisabled();
  });

  it("keeps the previously applied filter in the address while the pair is invalid", async () => {
    const onApply = vi.fn();
    renderPanel({ address: "/gaps?since=2024-01-01&until=2024-01-31", onApply });

    fireEvent.change(screen.getByLabelText("End date"), { target: { value: "2023-12-01" } });
    expect(screen.getByRole("button", { name: "Apply filters" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Apply filters" }));

    expect(onApply).not.toHaveBeenCalled();
    expect(search()).toContain("since=2024-01-01");
    expect(search()).toContain("until=2024-01-31");
  });

  it("accepts equal dates and enables Apply once the order is fixed", () => {
    renderPanel();
    fireEvent.change(screen.getByLabelText("Start date"), { target: { value: "2024-05-10" } });
    fireEvent.change(screen.getByLabelText("End date"), { target: { value: "2024-05-01" } });
    expect(screen.getByRole("button", { name: "Apply filters" })).toBeDisabled();

    fireEvent.change(screen.getByLabelText("End date"), { target: { value: "2024-05-10" } });
    expect(screen.queryByText(DATE_ORDER_MESSAGE)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Apply filters" })).toBeEnabled();
  });
});

describe("FilterPanel: apply and clear", () => {
  it("writes the applied selection to the address and calls onApply", async () => {
    const user = userEvent.setup();
    const onApply = vi.fn();
    renderPanel({ registry: registryOf([ID_A, "Algebra"], [ID_B, "Biology"]), address: "/gaps?tab=summary", onApply });

    await user.click(screen.getByLabelText("Biology"));
    fireEvent.change(screen.getByLabelText("Start date"), { target: { value: "2024-03-01" } });
    await user.click(screen.getByLabelText("Completed attempts only"));
    await user.click(screen.getByRole("button", { name: "Apply filters" }));

    expect(onApply).toHaveBeenCalledWith({
      topicIds: [ID_B],
      since: "2024-03-01",
      until: null,
      completedOnly: true,
    });
    const params = new URLSearchParams(search());
    expect(params.get("topic_ids")).toBe(ID_B);
    expect(params.get("since")).toBe("2024-03-01");
    expect(params.get("completed_only")).toBe("true");
    expect(params.has("until")).toBe(false);
    expect(params.get("tab")).toBe("summary");
  });

  it("resets the controls, removes only filter keys from the address and calls onClear", async () => {
    const user = userEvent.setup();
    const onClear = vi.fn();
    renderPanel({
      registry: registryOf([ID_A, "Algebra"]),
      address: `/gaps?tab=summary&topic_ids=${ID_A}&since=2024-01-01&completed_only=true`,
      onClear,
    });
    expect(screen.getByLabelText("Algebra")).toBeChecked();

    await user.click(screen.getByRole("button", { name: "Clear filters" }));

    expect(onClear).toHaveBeenCalledTimes(1);
    expect(search()).toBe("?tab=summary");
    expect(screen.getByLabelText("Algebra")).not.toBeChecked();
    expect(screen.getByLabelText("Start date")).toHaveValue("");
    expect(screen.getByLabelText("Completed attempts only")).not.toBeChecked();
  });

  it("describes the completed-only toggle with the explanatory note", () => {
    renderPanel();
    const toggle = screen.getByLabelText("Completed attempts only");
    const note = screen.getByTestId("filter-completed-note");
    expect(note).toHaveTextContent(COMPLETED_ONLY_NOTE);
    expect(toggle.getAttribute("aria-describedby")).toBe(note.id);
  });
});

describe("FilterPanel: manual topics (Req 7.3, 7.4)", () => {
  it("adds a topic by id, selects nothing automatically and rejects a duplicate", async () => {
    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByRole("button", { name: "Add topic by id" }));
    await user.type(screen.getByLabelText("Topic id"), ID_A);
    await user.type(screen.getByLabelText("Display name (optional)"), "Chemistry");
    await user.click(screen.getByRole("button", { name: "Add topic" }));

    expect(screen.getByLabelText("Chemistry")).not.toBeChecked();
    expect(screen.queryByTestId("manual-topic-form")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Add topic by id" }));
    await user.type(screen.getByLabelText("Topic id"), ID_A.toUpperCase());
    await user.click(screen.getByRole("button", { name: "Add topic" }));
    expect(screen.getByTestId("manual-topic-duplicate")).toHaveTextContent(DUPLICATE_TOPIC_MESSAGE);
  });

  it("shows a linked field error for an invalid id and keeps the typed value", async () => {
    const user = userEvent.setup();
    renderPanel();
    await user.click(screen.getByRole("button", { name: "Add topic by id" }));
    const input = screen.getByLabelText("Topic id");
    await user.type(input, "not-a-uuid");
    await user.click(screen.getByRole("button", { name: "Add topic" }));

    expect(input).toHaveAttribute("aria-invalid", "true");
    expect(input).toHaveValue("not-a-uuid");
    const error = screen.getByTestId(`field-error-${input.id}`);
    expect(input.getAttribute("aria-describedby")).toContain(error.id);
  });

  it("removes a manual topic from the registry and the selection", async () => {
    const user = userEvent.setup();
    renderPanel();
    await user.click(screen.getByRole("button", { name: "Add topic by id" }));
    await user.type(screen.getByLabelText("Topic id"), ID_A);
    await user.type(screen.getByLabelText("Display name (optional)"), "Chemistry");
    await user.click(screen.getByRole("button", { name: "Add topic" }));
    await user.click(screen.getByLabelText("Chemistry"));

    await user.click(screen.getByRole("button", { name: "Remove Chemistry" }));

    expect(screen.queryByLabelText("Chemistry")).not.toBeInTheDocument();
    expect(screen.getByTestId("filter-empty-registry")).toBeInTheDocument();
  });
});

describe("FilterPanel: axe scans (Req 17.3)", () => {
  it("has no violations with an empty registry", async () => {
    const { container } = renderPanel();
    expect(await axe(container)).toHaveNoViolations();
  });

  it("has no violations with topics, selected values and the manual form open", async () => {
    const user = userEvent.setup();
    const { container } = renderPanel({
      registry: registryOf([ID_A, "Algebra"], [ID_B, "Biology"]),
      address: `/gaps?topic_ids=${ID_A}&since=2024-01-01&until=2024-02-01&completed_only=true`,
    });
    await user.click(screen.getByRole("button", { name: "Add topic by id" }));
    expect(await axe(container)).toHaveNoViolations();
  });

  it("has no violations with the date-order error and the cap message shown", async () => {
    const user = userEvent.setup();
    const ids = Array.from({ length: 51 }, (_, i) => uuid(i + 1));
    const registry = registryOf(...ids.map((id, i): [string, string] => [id, `Topic ${String(i + 1).padStart(2, "0")}`]));
    const { container } = renderPanel({ registry, address: `/gaps?topic_ids=${ids.slice(0, 50).join(",")}&since=2024-01-02&until=2024-01-03` });
    await user.click(screen.getByLabelText("Topic 51"));
    fireEvent.change(screen.getByLabelText("End date"), { target: { value: "2024-01-01" } });
    expect(screen.getByTestId("filter-cap-message")).toBeInTheDocument();
    expect(screen.getByText(DATE_ORDER_MESSAGE)).toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();
  });

  it("has no violations with the dropped-filters notice and hidden topic selection", async () => {
    const { container } = renderPanel({ address: "/gaps?since=bad", hideTopicSelection: true });
    expect(screen.getByTestId("filter-dropped-notice")).toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();
  });
});
