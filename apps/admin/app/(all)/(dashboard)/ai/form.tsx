/**
 * Copyright (c) 2023-present Plane Software, Inc. and contributors
 * SPDX-License-Identifier: AGPL-3.0-only
 * See the LICENSE file for details.
 */

import { useId } from "react";
import { Controller, useForm } from "react-hook-form";
import { Button } from "@makeplane/propel/components/button";
import { Select, SelectContent, SelectItem, SelectList, SelectTrigger } from "@makeplane/propel/components/select";
import type { IFormattedInstanceConfiguration, TInstanceAIConfigurationKeys } from "@plane/types";
// components
import type { TControllerInputFormField } from "@/components/common/controller-input";
import { ControllerInput } from "@/components/common/controller-input";
import { setToast } from "@plane/blocks/toast";
// hooks
import { useInstance } from "@/hooks/store";

type IInstanceAIForm = {
  config: IFormattedInstanceConfiguration;
};

type AIFormValues = Record<TInstanceAIConfigurationKeys, string>;

type TAIProviderKey = "openai" | "nvidia" | "anthropic" | "gemini" | "custom";

type TAIProvider = {
  label: string;
  defaultBaseUrl: string;
  modelPlaceholder: string;
};

const AI_PROVIDERS: Record<TAIProviderKey, TAIProvider> = {
  openai: {
    label: "OpenAI",
    defaultBaseUrl: "https://api.openai.com/v1",
    modelPlaceholder: "gpt-4o-mini",
  },
  nvidia: {
    label: "NVIDIA (NIM)",
    defaultBaseUrl: "https://integrate.api.nvidia.com/v1",
    modelPlaceholder: "nvidia/nemotron-3.5-lightning-30b-a3b",
  },
  anthropic: {
    label: "Anthropic",
    defaultBaseUrl: "https://api.anthropic.com/v1",
    modelPlaceholder: "claude-3-5-sonnet-20240620",
  },
  gemini: {
    label: "Google Gemini",
    defaultBaseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
    modelPlaceholder: "gemini-1.5-pro-latest",
  },
  custom: {
    label: "Custom (OpenAI compatible)",
    defaultBaseUrl: "",
    modelPlaceholder: "my-model",
  },
};

const PROVIDER_ITEMS = Object.fromEntries(
  Object.entries(AI_PROVIDERS).map(([key, provider]) => [key, provider.label])
) as Record<TAIProviderKey, string>;

// Values that belong to a provider rather than to the operator: when switching providers,
// these are replaced instead of being carried over and silently breaking the new endpoint.
const MODEL_PLACEHOLDERS = new Set(Object.values(AI_PROVIDERS).map((provider) => provider.modelPlaceholder));
const DEFAULT_BASE_URLS = new Set(
  Object.values(AI_PROVIDERS)
    .map((provider) => provider.defaultBaseUrl)
    .filter(Boolean)
);

const normalizeBaseUrl = (value: string) => value.trim().replace(/\/+$/, "");

export function InstanceAIForm(props: IInstanceAIForm) {
  const { config } = props;
  const providerLabelId = useId();
  // store
  const { updateInstanceConfigurations } = useInstance();
  // form data
  const {
    handleSubmit,
    control,
    watch,
    getValues,
    setValue,
    setError,
    formState: { errors, isSubmitting },
  } = useForm<AIFormValues>({
    defaultValues: {
      LLM_PROVIDER: config["LLM_PROVIDER"] || "openai",
      LLM_MODEL: config["LLM_MODEL"],
      LLM_BASE_URL: config["LLM_BASE_URL"],
      LLM_API_KEY: config["LLM_API_KEY"],
    },
  });

  const providerKey = (watch("LLM_PROVIDER") || "openai") as TAIProviderKey;
  const provider = AI_PROVIDERS[providerKey] ?? AI_PROVIDERS.openai;

  const handleProviderChange = (value: TAIProviderKey) => {
    const nextProvider = AI_PROVIDERS[value];
    const currentModel = (getValues("LLM_MODEL") || "").trim();
    const currentBaseUrl = normalizeBaseUrl(getValues("LLM_BASE_URL") || "");

    setValue("LLM_PROVIDER", value, { shouldDirty: true });

    if (!currentModel || MODEL_PLACEHOLDERS.has(currentModel)) {
      setValue("LLM_MODEL", nextProvider.modelPlaceholder, { shouldDirty: true });
    }
    // An empty base URL means "use the provider default", so a stale default from the
    // previous provider is cleared rather than carried over.
    if (!currentBaseUrl || DEFAULT_BASE_URLS.has(currentBaseUrl)) {
      setValue("LLM_BASE_URL", "", { shouldDirty: true });
    }
  };

  const aiFormFields: TControllerInputFormField<AIFormValues>[] = [
    {
      key: "LLM_MODEL",
      type: "text",
      label: "Model",
      description:
        providerKey === "nvidia"
          ? "Model id from the NVIDIA catalog. Models retired by NVIDIA return 410, so check build.nvidia.com/models."
          : "Model id served by the provider, e.g. an id from its catalog.",
      placeholder: provider.modelPlaceholder,
      error: Boolean(errors.LLM_MODEL),
      required: false,
    },
    {
      key: "LLM_BASE_URL",
      type: "text",
      label: "Base URL",
      description: provider.defaultBaseUrl
        ? `Optional. Leave empty to use ${provider.defaultBaseUrl}.`
        : "Required for custom providers. Any OpenAI-compatible endpoint works.",
      placeholder: provider.defaultBaseUrl || "https://my-gateway.example.com/v1",
      error: Boolean(errors.LLM_BASE_URL),
      required: false,
    },
    {
      key: "LLM_API_KEY",
      type: "password",
      label: "API key",
      description: "Stored encrypted in the instance configuration.",
      placeholder: providerKey === "nvidia" ? "nvapi-..." : "sk-...",
      error: Boolean(errors.LLM_API_KEY),
      required: false,
    },
  ];

  const onSubmit = async (formData: AIFormValues) => {
    const baseUrl = normalizeBaseUrl(formData.LLM_BASE_URL || "");

    if (providerKey === "custom" && !baseUrl) {
      setError("LLM_BASE_URL", { type: "required", message: "Base URL is required for custom providers." });
      setToast({
        type: "error",
        title: "Base URL required",
        message: "Custom providers need an OpenAI-compatible base URL.",
      });
      return;
    }

    if (baseUrl && !/^https?:\/\//i.test(baseUrl)) {
      setError("LLM_BASE_URL", { type: "validate", message: "Base URL must start with http:// or https://." });
      setToast({
        type: "error",
        title: "Invalid base URL",
        message: "Base URL must start with http:// or https://.",
      });
      return;
    }

    await updateInstanceConfigurations({ ...formData, LLM_BASE_URL: baseUrl })
      .then(() =>
        setToast({
          type: "success",
          title: "Success",
          message: "AI Settings updated successfully",
        })
      )
      .catch((error) => {
        console.error(error);
        const message =
          (error as { response?: { data?: { error?: string } } })?.response?.data?.error ??
          "Failed to update AI settings. Please try again.";
        setToast({ type: "error", title: "Could not save AI settings", message });
      });
  };

  return (
    <div className="space-y-8">
      <div className="space-y-3">
        <div>
          <div className="pb-1 text-h6-medium text-primary">Provider</div>
          <div className="text-body-sm-regular text-tertiary">
            Any OpenAI-compatible provider works. NVIDIA uses the hosted NIM API from build.nvidia.com.
          </div>
        </div>
        <div className="grid w-full grid-cols-1 items-center justify-between gap-x-12 gap-y-8 lg:grid-cols-3">
          <div className="flex flex-col gap-1">
            <span id={providerLabelId} className="text-body-xs-medium text-primary">
              Provider
            </span>
            <Controller
              control={control}
              name="LLM_PROVIDER"
              render={({ field }) => (
                <Select
                  items={PROVIDER_ITEMS}
                  value={(field.value as TAIProviderKey) || "openai"}
                  onValueChange={(value) => handleProviderChange(value as TAIProviderKey)}
                >
                  <SelectTrigger
                    variant="secondary"
                    size="lg"
                    placeholder="Select a provider"
                    aria-labelledby={providerLabelId}
                  />
                  <SelectContent>
                    <SelectList>
                      {(Object.keys(AI_PROVIDERS) as TAIProviderKey[]).map((key) => (
                        <SelectItem key={key} value={key} label={AI_PROVIDERS[key].label} size="lg" />
                      ))}
                    </SelectList>
                  </SelectContent>
                </Select>
              )}
            />
          </div>
          {aiFormFields.map((field) => (
            <ControllerInput
              key={field.key}
              control={control}
              type={field.type}
              name={field.key}
              label={field.label}
              description={field.description}
              placeholder={field.placeholder}
              error={field.error}
              required={field.required}
            />
          ))}
        </div>
      </div>

      <div className="flex flex-col items-start gap-4">
        <Button
          variant="primary"
          size="md"
          stretch="auto"
          onClick={handleSubmit(onSubmit)}
          loading={isSubmitting}
          label={isSubmitting ? "Saving" : "Save changes"}
        />

        <div className="relative inline-flex items-center gap-1.5 rounded-sm border border-accent-subtle bg-accent-subtle px-4 py-2 text-caption-sm-regular text-accent-secondary">
          <div>
            Self-hosting a model? Pick <span className="font-medium">Custom</span> and point the Base URL at your
            OpenAI-compatible endpoint.
          </div>
        </div>
      </div>
    </div>
  );
}
