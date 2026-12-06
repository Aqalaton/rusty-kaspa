//! End-to-end test of the autonomous-covenant keeper (draft KIP "Autonomous Covenants") on simnet.
//!
//! A wallet creates a `Renew` coin with a registration record in the creating transaction's payload, and from then on nobody
//! sends anything: the node's keeper notices each due execution, submits it to its own mempool, and the blocks the test mines
//! from ordinary block templates carry them, until the coin runs out and pays its end address.

use crate::common::{daemon::Daemon, fee, utils::fetch_spendable_utxos};
use kaspa_addresses::{Address, Prefix, Version};
use kaspa_alloc::init_allocator_with_default_settings;
use kaspa_consensus::params::SIMNET_PARAMS;
use kaspa_consensus_core::{
    constants::TX_VERSION_TOCCATA,
    mass::ComputeBudget,
    sign::sign_with_multiple_v2,
    subnets::SUBNETWORK_ID_NATIVE,
    tx::{MutableTransaction, Transaction, TransactionInput, TransactionOutpoint, TransactionOutput, UtxoEntry},
};
use kaspa_grpc_client::GrpcClient;
use kaspa_rpc_core::api::rpc::RpcApi;
use kaspa_txscript::{
    autonomous::{AutonomousCovenant, DUST_MIN, Template, data_hash},
    extract_script_pub_key_address, pay_to_address_script,
};
use kaspad_lib::args::Args;
use rand::thread_rng;
use std::time::Duration;

const KAS: u64 = 100_000_000;

async fn virtual_daa(client: &GrpcClient) -> u64 {
    client.get_server_info().await.unwrap().virtual_daa_score
}

/// Mines one block from the node's own template and waits until the node has processed it.
async fn mine(client: &GrpcClient, pay: &Address) {
    let before = virtual_daa(client).await;
    let template = client.get_block_template(pay.clone(), vec![]).await.unwrap();
    client.submit_block(template.block, false).await.unwrap();
    for _ in 0..200 {
        if virtual_daa(client).await > before {
            // give the mempool (and the keeper) a moment to process the block
            tokio::time::sleep(Duration::from_millis(30)).await;
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("block was not processed");
}

async fn balance(client: &GrpcClient, address: &Address) -> u64 {
    client.get_utxos_by_addresses(vec![address.clone()]).await.unwrap().iter().map(|u| u.utxo_entry.amount).sum()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn daemon_autonomous_renew_test() {
    init_allocator_with_default_settings();
    kaspa_core::log::try_init_logger("INFO,kaspa_mining=debug");

    let args = Args {
        simnet: true,
        unsafe_rpc: true,
        enable_unsynced_mining: true,
        disable_upnp: true,
        utxoindex: true,
        autonomous: true,
        ..Default::default()
    };
    let mut kaspad = Daemon::new_random_with_args(args, 10);
    let client = kaspad.start().await;

    let (miner_sk, miner_pk) = secp256k1::generate_keypair(&mut thread_rng());
    let miner = Address::new(kaspad.network.into(), Version::PubKey, &miner_pk.x_only_public_key().0.serialize());
    let (_end_sk, end_pk) = secp256k1::generate_keypair(&mut thread_rng());
    let end = Address::new(kaspad.network.into(), Version::PubKey, &end_pk.x_only_public_key().0.serialize());
    let blank = Address::new(kaspad.network.into(), Version::PubKey, &[0; 32]);

    // Mature some coinbase outputs
    let maturity = SIMNET_PARAMS.coinbase_maturity();
    for _ in 0..maturity + 3 {
        mine(&client, &miner).await;
    }
    let utxos = fetch_spendable_utxos(&client, miner.clone(), maturity).await;
    let (funding_outpoint, funding_entry) = utxos[0].clone();

    // The coin: re-post `data` every 10 DAA score, tip 0.05 KAS, then pay what is left to `end`.
    const PERIOD: u64 = 10;
    const TIP: u64 = KAS / 20;
    let data = b"autonomous covenant keeper: world snapshot #1".to_vec();
    let covenant = AutonomousCovenant::new(Template::Renew {
        period: PERIOD,
        tip: TIP,
        data_hash: data_hash(&data),
        end_spk: pay_to_address_script(&end),
    });
    let coin_spk = covenant.script_public_key().unwrap();
    let coin_address = extract_script_pub_key_address(&coin_spk, Prefix::Simnet).unwrap();

    // 0.3 KAS: continues at 0.30, 0.25 and 0.20 KAS, then ends at 0.15 paying 0.10 KAS to `end` (four executions).
    const COIN: u64 = 2 * TIP + DUST_MIN + 2 * TIP;
    assert_eq!(COIN, 30_000_000);
    let build_creating = |fee: u64| {
        Transaction::new(
            TX_VERSION_TOCCATA,
            vec![TransactionInput::new_with_compute_budget(funding_outpoint, vec![], 0, 0)],
            vec![
                TransactionOutput::new(COIN, coin_spk.clone()),
                TransactionOutput::new(funding_entry.amount - COIN - fee, pay_to_address_script(&miner)),
            ],
            0,
            SUBNETWORK_ID_NATIVE,
            0,
            covenant.registration_payload(0, &data).unwrap(),
        )
    };
    let creating_fee = fee::calc_from_probe(|| {
        let mut t = build_creating(0);
        t.inputs[0].signature_script = vec![0; 66];
        t.inputs[0].compute_commit = ComputeBudget(10).into();
        t
    }) * 2;
    let signed = sign_with_multiple_v2(
        MutableTransaction::with_entries(build_creating(creating_fee), vec![funding_entry.clone()]),
        &[miner_sk.secret_bytes()],
    )
    .unwrap();
    let mut creating = signed.tx;
    creating.inputs[0].compute_commit = ComputeBudget(10).into();
    creating.finalize();
    client.submit_transaction((&creating).into(), false).await.unwrap();

    // The tip must pay the execution's minimum relay fee
    let probe_entry = UtxoEntry::new(COIN, coin_spk.clone(), 0, false, None);
    let probe = covenant.build_execution(TransactionOutpoint::new(creating.id(), 0), &probe_entry, &data).unwrap();
    let needed = fee::calc_for_transaction(&probe);
    println!(
        "execution: {} payload bytes, compute budget {:?}, needs fee {needed}, tip {TIP}",
        probe.payload.len(),
        probe.inputs[0].compute_commit
    );
    assert!(TIP >= needed);

    // From here on the test only mines blocks. Watch the coin move along by itself, and check that each step is exactly the
    // execution we build ourselves from the same coin (the keeper's transaction is the canonical one).
    let mut seen_coin_values = vec![];
    let mut expected_next: Option<kaspa_consensus_core::tx::TransactionId> = None;
    for _ in 0..150 {
        mine(&client, &blank).await;
        let coins = client.get_utxos_by_addresses(vec![coin_address.clone()]).await.unwrap();
        if let Some(c) = coins.first()
            && seen_coin_values.last() != Some(&c.utxo_entry.amount)
        {
            println!("DAA {}: coin {} worth {}", virtual_daa(&client).await, c.outpoint.transaction_id, c.utxo_entry.amount);
            if let Some(id) = expected_next {
                assert_eq!(c.outpoint.transaction_id, id, "the coin was moved by a transaction other than the canonical execution");
            }
            seen_coin_values.push(c.utxo_entry.amount);
            let outpoint = TransactionOutpoint::from(c.outpoint);
            let entry = UtxoEntry::from(c.utxo_entry.clone());
            expected_next = Some(covenant.build_execution(outpoint, &entry, &data).unwrap().id());
        }
        let paid = client.get_utxos_by_addresses(vec![end.clone()]).await.unwrap();
        if let Some(p) = paid.first() {
            assert_eq!(Some(p.outpoint.transaction_id), expected_next, "the end payment should be the canonical last execution");
            break;
        }
    }

    assert_eq!(
        seen_coin_values,
        vec![COIN, COIN - TIP, COIN - 2 * TIP, COIN - 3 * TIP],
        "the coin should renew itself three times before ending"
    );
    assert_eq!(balance(&client, &end).await, COIN - 4 * TIP, "the last execution pays what is left to the end address");
    assert!(client.get_utxos_by_addresses(vec![coin_address.clone()]).await.unwrap().is_empty());

    client.disconnect().await.unwrap();
    drop(client);
    kaspad.shutdown();
}

/// Creates `value` sompi at `spk` from one mature coinbase output, with `payload` (a registration record), and submits it.
async fn fund(
    client: &GrpcClient,
    funding: &(TransactionOutpoint, UtxoEntry),
    key: &secp256k1::SecretKey,
    change: &Address,
    spk: kaspa_consensus_core::tx::ScriptPublicKey,
    value: u64,
    payload: Vec<u8>,
) -> Transaction {
    let (outpoint, entry) = funding.clone();
    let build = |fee: u64| {
        Transaction::new(
            TX_VERSION_TOCCATA,
            vec![TransactionInput::new_with_compute_budget(outpoint, vec![], 0, 0)],
            vec![
                TransactionOutput::new(value, spk.clone()),
                TransactionOutput::new(entry.amount - value - fee, pay_to_address_script(change)),
            ],
            0,
            SUBNETWORK_ID_NATIVE,
            0,
            payload.clone(),
        )
    };
    let fee = fee::calc_from_probe(|| {
        let mut t = build(0);
        t.inputs[0].signature_script = vec![0; 66];
        t.inputs[0].compute_commit = ComputeBudget(10).into();
        t
    }) * 2;
    let mut tx =
        sign_with_multiple_v2(MutableTransaction::with_entries(build(fee), vec![entry.clone()]), &[key.secret_bytes()]).unwrap().tx;
    tx.inputs[0].compute_commit = ComputeBudget(10).into();
    tx.finalize();
    client.submit_transaction((&tx).into(), false).await.unwrap();
    tx
}

/// A stream coin paying a recipient every period, a release coin refunding its owner at its deadline (the timeout leg of a
/// swap), and a second release coin claimed early through its hash-lock manual branch, which the keeper must then leave alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn daemon_autonomous_stream_and_release_test() {
    init_allocator_with_default_settings();
    kaspa_core::log::try_init_logger("INFO,kaspa_mining=debug");

    let args = Args {
        simnet: true,
        unsafe_rpc: true,
        enable_unsynced_mining: true,
        disable_upnp: true,
        utxoindex: true,
        autonomous: true,
        ..Default::default()
    };
    let mut kaspad = Daemon::new_random_with_args(args, 10);
    let client = kaspad.start().await;
    let network = kaspad.network;
    let new_address = || {
        let (_sk, pk) = secp256k1::generate_keypair(&mut thread_rng());
        Address::new(network.into(), Version::PubKey, &pk.x_only_public_key().0.serialize())
    };

    let (miner_sk, miner_pk) = secp256k1::generate_keypair(&mut thread_rng());
    let miner = Address::new(network.into(), Version::PubKey, &miner_pk.x_only_public_key().0.serialize());
    let blank = Address::new(network.into(), Version::PubKey, &[0; 32]);
    let (recipient, owner, owner2, claimer) = (new_address(), new_address(), new_address(), new_address());

    let maturity = SIMNET_PARAMS.coinbase_maturity();
    for _ in 0..maturity + 5 {
        mine(&client, &miner).await;
    }
    let utxos = fetch_spendable_utxos(&client, miner.clone(), maturity).await;
    assert!(utxos.len() >= 3);

    const TIP: u64 = KAS / 100;
    let start = virtual_daa(&client).await;

    // 1. Stream: 0.2 KAS every 10 DAA score from 1 KAS. Pays 0.2 three times (1.00 -> 0.79 -> 0.58 -> 0.37), then 0.36 at the end.
    let stream = AutonomousCovenant::new(Template::Stream {
        period: 10,
        amount: KAS / 5,
        tip: TIP,
        recipient_spk: pay_to_address_script(&recipient),
    });
    fund(
        &client,
        &utxos[0],
        &miner_sk,
        &miner,
        stream.script_public_key().unwrap(),
        KAS,
        stream.registration_payload(0, &[]).unwrap(),
    )
    .await;

    // 2 and 3. Release coins with a hash-lock manual branch (anyone with the secret may take the coin before the deadline).
    let secret = b"the swap secret".to_vec();
    let manual = kaspa_txscript::script_builder::ScriptBuilder::new()
        .add_op(kaspa_txscript::opcodes::codes::OpBlake2b)
        .unwrap()
        .add_data(&data_hash(&secret))
        .unwrap()
        .add_op(kaspa_txscript::opcodes::codes::OpEqual)
        .unwrap()
        .drain();
    let release = |deadline: u64, dest: &Address| {
        AutonomousCovenant::with_manual_branch(
            Template::Release { deadline, tip: TIP, dest_spk: pay_to_address_script(dest) },
            manual.clone(),
        )
        .unwrap()
    };
    let refund = release(start + 30, &owner);
    fund(
        &client,
        &utxos[1],
        &miner_sk,
        &miner,
        refund.script_public_key().unwrap(),
        KAS,
        refund.registration_payload(0, &[]).unwrap(),
    )
    .await;
    let claimed = release(start + 40, &owner2);
    let claimed_tx = fund(
        &client,
        &utxos[2],
        &miner_sk,
        &miner,
        claimed.script_public_key().unwrap(),
        KAS,
        claimed.registration_payload(0, &[]).unwrap(),
    )
    .await;
    mine(&client, &blank).await;
    mine(&client, &blank).await;

    // The counterparty claims coin 3 right away with the secret (the manual branch: <secret> OpTrue <redeem>).
    let redeem = claimed.redeem_script().unwrap();
    let sig = kaspa_txscript::script_builder::ScriptBuilder::new()
        .add_data(&secret)
        .unwrap()
        .add_i64(1)
        .unwrap()
        .add_data(&redeem)
        .unwrap()
        .drain();
    let claim = Transaction::new(
        TX_VERSION_TOCCATA,
        vec![TransactionInput::new_with_compute_budget(TransactionOutpoint::new(claimed_tx.id(), 0), sig, 0, 0)],
        vec![TransactionOutput::new(KAS - TIP, pay_to_address_script(&claimer))],
        0,
        SUBNETWORK_ID_NATIVE,
        0,
        vec![],
    );
    client.submit_transaction((&claim).into(), false).await.unwrap();

    // From here on, only mining.
    for _ in 0..80 {
        mine(&client, &blank).await;
        if virtual_daa(&client).await > start + 60 && balance(&client, &recipient).await >= KAS - 4 * TIP {
            break;
        }
    }

    let paid: Vec<u64> = {
        let mut v: Vec<u64> =
            client.get_utxos_by_addresses(vec![recipient.clone()]).await.unwrap().iter().map(|u| u.utxo_entry.amount).collect();
        v.sort();
        v
    };
    println!("stream payments: {paid:?}");
    assert_eq!(paid, vec![KAS / 5, KAS / 5, KAS / 5, KAS - 3 * KAS / 5 - 4 * TIP], "three payments of 0.2 KAS, then the rest");
    assert_eq!(balance(&client, &owner).await, KAS - TIP, "the unclaimed swap coin refunds itself at its deadline");
    assert_eq!(balance(&client, &claimer).await, KAS - TIP, "the claim through the manual branch goes through");
    assert_eq!(balance(&client, &owner2).await, 0, "a claimed coin is never released");
    for cov in [&stream, &refund, &claimed] {
        let address = extract_script_pub_key_address(&cov.script_public_key().unwrap(), Prefix::Simnet).unwrap();
        assert!(client.get_utxos_by_addresses(vec![address]).await.unwrap().is_empty(), "no autonomous coin is left");
    }

    client.disconnect().await.unwrap();
    drop(client);
    kaspad.shutdown();
}
