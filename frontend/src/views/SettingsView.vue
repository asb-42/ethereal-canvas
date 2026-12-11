<script setup lang="ts">
import { ref } from 'vue'
import Button from 'primevue/button'
import Card from 'primevue/card'
import InputText from 'primevue/inputtext'
import Message from 'primevue/message'
import { api, getToken, setToken } from '../api/client'

const token = ref(getToken())
const status = ref('')

function save(): void {
  setToken(token.value.trim())
  status.value = 'Token saved in this browser.'
}

async function check(): Promise<void> {
  try {
    await api.health()
    status.value = 'API reachable.'
  } catch (err) {
    status.value = `API error: ${err instanceof Error ? err.message : String(err)}`
  }
}
</script>

<template>
  <div class="page">
    <Card>
      <template #title>Settings</template>
      <template #content>
        <div class="field">
          <label>API token (EC_API_TOKEN)</label>
          <InputText v-model="token" type="password" placeholder="Bearer token" />
          <small class="muted">
            Stored only in this browser (localStorage). SSE and file downloads use it too.
          </small>
        </div>
        <div class="row">
          <Button label="Save token" icon="pi pi-save" @click="save" />
          <Button label="Check API" icon="pi pi-heart" severity="secondary" @click="check" />
        </div>
        <Message v-if="status" :closable="false" severity="info" style="margin-top: 1rem">
          {{ status }}
        </Message>
      </template>
    </Card>
  </div>
</template>
